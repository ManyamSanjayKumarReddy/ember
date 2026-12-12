//! One shared rayon thread pool, resizable from Python.
//!
//! rayon pools use *work stealing*: each worker has a queue of tasks; a worker
//! that runs out steals from another's queue. Cut the work into many small
//! tasks and the fast P-cores simply finish more of them than the slow E-cores,
//! instead of everyone waiting for the slowest (BUILD_LOG Step 31b).

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::{Arc, Mutex};

static POOL: Mutex<Option<Arc<ThreadPool>>> = Mutex::new(None);

fn build(threads: usize) -> Arc<ThreadPool> {
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("engine-rs-{i}"))
            .build()
            .expect("failed to start thread pool"),
    )
}

/// Use `threads` worker threads from now on (0 = one per logical CPU).
pub fn set_threads(threads: usize) {
    *POOL.lock().unwrap() = Some(build(threads));
}

/// The current pool (created with one thread per logical CPU on first use).
pub fn get() -> Arc<ThreadPool> {
    POOL.lock().unwrap().get_or_insert_with(|| build(0)).clone()
}

pub fn threads() -> usize {
    get().current_num_threads()
}
