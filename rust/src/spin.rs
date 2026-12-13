//! A small worker pool whose idle workers *spin* (busy-wait) instead of sleeping (Step 44b).
//!
//! Why: a decode step is ~10 short parallel pieces per layer with gaps between them. rayon's
//! workers fall asleep within microseconds of finishing a task, so the CPU sees idle cores and
//! (Intel HWP, power-saving mode) lowers the clock: measured 1.7 GHz for us vs 2.2 GHz for
//! llama.cpp, whose threads spin, with the same tokens per GHz (BUILD_LOG Step 44a). Spinning
//! workers look busy, so the clock stays up, and they start a new job in well under a microsecond.
//!
//! Protocol: the caller publishes a job (a `Fn(task index)`), bumps `epoch`, works on tasks
//! itself, then spins until every worker has reported back. Workers grab task numbers from an
//! atomic counter, so fast cores simply take more tasks. After `SPIN_FOR` without a new job a
//! worker sleeps on a condition variable, so an idle engine doesn't burn the battery.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long an idle worker keeps spinning before it sleeps: longer than the Python glue
/// between two layers or two decode steps (~0.1–1 ms), short enough not to matter when idle.
const SPIN_FOR: Duration = Duration::from_millis(5);

type Job = dyn Fn(usize) + Sync;

struct Shared {
    epoch: AtomicU64,                       // bumped once per job
    job: UnsafeCell<Option<*const Job>>,    // valid while the job's `run` call is in progress
    n: AtomicUsize,                         // number of tasks in the current job
    next: AtomicUsize,                      // next task number to hand out
    pending: AtomicUsize,                   // workers that haven't finished the current job
    sleeping: AtomicUsize,                  // workers waiting on `wake`
    quit: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is written only by the thread holding `Pool::busy`, before the Release bump of
// `epoch`; workers read it only after an Acquire load sees that bump, and `run` doesn't return
// (so the pointee stays alive and `job` isn't rewritten) until every worker has finished.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    busy: Mutex<()>,   // one job at a time (several Python threads may call in)
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0), job: UnsafeCell::new(None), n: AtomicUsize::new(0),
            next: AtomicUsize::new(0), pending: AtomicUsize::new(0), sleeping: AtomicUsize::new(0),
            quit: AtomicBool::new(false), lock: Mutex::new(()), wake: Condvar::new(),
        });
        let workers = (0..threads.saturating_sub(1)).map(|i| {
            let sh = shared.clone();
            std::thread::Builder::new().name(format!("engine-spin-{i}")).spawn(move || worker(&sh))
                .expect("failed to start spin worker")
        }).collect();
        Pool { shared, workers, busy: Mutex::new(()) }
    }

    /// Call f(0), f(1), ..., f(n - 1), spread over the workers and the calling thread.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let sh = &*self.shared;
        let guard = if n > 1 && !self.workers.is_empty() { self.busy.try_lock().ok() } else { None };
        let Some(_guard) = guard else {
            // a single task, no workers, or another thread's job in progress: do it here
            (0..n).for_each(f);
            return;
        };
        // SAFETY: we hold `busy`, and the previous job's workers have all finished (its `run`
        // waited for that), so no one reads `job` now. The lifetime is erased; see `Shared`.
        unsafe { *sh.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), *const Job>(f)) };
        sh.n.store(n, Ordering::Relaxed);
        sh.next.store(0, Ordering::Relaxed);
        sh.pending.store(self.workers.len(), Ordering::Relaxed);
        sh.epoch.fetch_add(1, Ordering::Release);
        if sh.sleeping.load(Ordering::Acquire) > 0 {
            let _l = sh.lock.lock().unwrap();
            sh.wake.notify_all();
        }
        take_tasks(sh, f);
        while sh.pending.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
        {
            let _l = self.shared.lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn take_tasks(sh: &Shared, f: &(dyn Fn(usize) + Sync)) {
    let n = sh.n.load(Ordering::Relaxed);
    loop {
        let t = sh.next.fetch_add(1, Ordering::Relaxed);
        if t >= n {
            return;
        }
        f(t);
    }
}

fn worker(sh: &Shared) {
    let mut seen = 0u64;
    loop {
        // Wait for a new job: spin first, sleep after SPIN_FOR without one.
        let mut since: Option<Instant> = None;
        let mut i = 0u32;
        loop {
            if sh.quit.load(Ordering::Acquire) {
                return;
            }
            let e = sh.epoch.load(Ordering::Acquire);
            if e != seen {
                seen = e;
                break;
            }
            std::hint::spin_loop();
            i = i.wrapping_add(1);
            if i % 4096 == 0 {
                let now = Instant::now();
                if now - *since.get_or_insert(now) > SPIN_FOR {
                    let mut l = sh.lock.lock().unwrap();
                    sh.sleeping.fetch_add(1, Ordering::AcqRel);
                    // checked under the lock that `run` takes to notify: no lost wake-up
                    while sh.epoch.load(Ordering::Acquire) == seen && !sh.quit.load(Ordering::Acquire) {
                        l = sh.wake.wait(l).unwrap();
                    }
                    sh.sleeping.fetch_sub(1, Ordering::AcqRel);
                    since = None;
                }
            }
        }
        // SAFETY: the Acquire load of `epoch` above saw the bump made after `job` was written,
        // and `run` keeps the job alive until we decrement `pending` below.
        let f = unsafe { &*(*sh.job.get()).expect("job published") };
        take_tasks(sh, f);
        sh.pending.fetch_sub(1, Ordering::Release);
    }
}

static POOL: Mutex<Option<Arc<Pool>>> = Mutex::new(None);

/// The spinning pool, with as many threads (counting the caller) as the rayon pool.
pub fn get() -> Arc<Pool> {
    let mut p = POOL.lock().unwrap();
    if let Some(pool) = p.as_ref() {
        if pool.workers.len() + 1 == crate::pool::threads() {
            return pool.clone();
        }
    }
    let pool = Arc::new(Pool::new(crate::pool::threads()));
    *p = Some(pool.clone());
    pool
}

/// f(0..n) in parallel for decode-sized work, on the spinning pool.
pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    get().run(n, f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_task_runs_exactly_once() {
        let pool = Pool::new(4);
        for n in [0usize, 1, 2, 3, 7, 100, 1000] {
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            for round in 0..50 {
                pool.run(n, &|i| { hits[i].fetch_add(1, Ordering::Relaxed); });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == round + 1), "n={n}");
            }
        }
    }

    #[test]
    fn workers_wake_up_after_sleeping() {
        let pool = Pool::new(3);
        std::thread::sleep(SPIN_FOR * 3);   // all workers asleep now
        let sum = AtomicU64::new(0);
        pool.run(64, &|i| { sum.fetch_add(i as u64, Ordering::Relaxed); });
        assert_eq!(sum.load(Ordering::Relaxed), 64 * 63 / 2);
    }
}
