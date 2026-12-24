use std::mem::ManuallyDrop;
use std::thread::{self, ThreadId};

pub struct OwnThread<T> {
    owner: ThreadId,
    value: ManuallyDrop<T>,
}

unsafe impl<T> Send for OwnThread<T> {}

impl<T> OwnThread<T> {
    pub fn new(value: T) -> Self {
        Self { owner: thread::current().id(), value: ManuallyDrop::new(value) }
    }

    pub fn get(&self) -> &T {
        self.check();
        &self.value
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.check();
        &mut self.value
    }

    fn is_home(&self) -> bool {
        thread::current().id() == self.owner
    }

    fn check(&self) {
        assert!(self.is_home(), "a value that belongs to one thread was used on another");
    }
}

impl<T> Drop for OwnThread<T> {
    fn drop(&mut self) {
        if self.is_home() {
            unsafe { ManuallyDrop::drop(&mut self.value) };
        } else {
            eprintln!("warning: a value was dropped away from its own thread and is kept until the program ends");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;

    struct Counted(Rc<Cell<usize>>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn a_value_is_used_and_dropped_only_on_its_own_thread() {
        let drops = Rc::new(Cell::new(0));
        let mut kept = OwnThread::new(Counted(Rc::clone(&drops)));
        assert_eq!(kept.get().0.get(), 0);
        kept.get_mut().0.set(5);
        drop(kept);
        assert_eq!(drops.get(), 6);

        let sent = OwnThread::new(Counted(Rc::clone(&drops)));
        assert!(thread::spawn(move || sent.get().0.get()).join().is_err());
        assert_eq!(drops.get(), 6);
    }
}
