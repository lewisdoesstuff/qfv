//! A short list kept on the stack: what one title call names is a handful of
//! items nearly always, and the calls that make these lists come by the
//! thousand a frame.

/// Items pushed one by one: the first `N` in place, all of them in a vector
/// once there are more. The order is the pushes'.
pub(crate) struct Few<T: Copy, const N: usize> {
    here: [T; N],
    /// Items in `here` (all of them while `more` is empty).
    n: usize,
    /// Every item, once more than `N` were pushed.
    more: Vec<T>,
}

impl<T: Copy, const N: usize> Few<T, N> {
    /// An empty list. `fill` is what the unused places hold; it is never read.
    pub(crate) const fn new(fill: T) -> Few<T, N> {
        Few {
            here: [fill; N],
            n: 0,
            more: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, item: T) {
        if self.n < N {
            self.here[self.n] = item;
            self.n += 1;
            return;
        }
        if self.more.is_empty() {
            self.more.reserve(N * 2 + 1);
            self.more.extend_from_slice(&self.here);
        }
        self.more.push(item);
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        if self.more.is_empty() {
            &self.here[..self.n]
        } else {
            &self.more
        }
    }
}

impl<T: Copy, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::Few;

    /// Every length around the change from the stack to the vector holds what
    /// was pushed, in order.
    #[test]
    fn a_few_is_what_was_pushed_in_order() {
        for len in 0..20usize {
            let mut few: Few<usize, 4> = Few::new(usize::MAX);
            for i in 0..len {
                few.push(i * 3);
            }
            let want: Vec<usize> = (0..len).map(|i| i * 3).collect();
            assert_eq!(few.as_slice(), want, "{len} items");
            assert_eq!(few.len(), len);
            assert_eq!(few.is_empty(), len == 0);
        }
    }

    #[test]
    fn a_few_that_fits_takes_no_memory() {
        let mut few: Few<u32, 3> = Few::new(0);
        for i in 0..3 {
            few.push(i);
        }
        assert_eq!(few.more.capacity(), 0);
        few.push(3);
        assert_eq!(few.as_slice(), [0, 1, 2, 3]);
        assert!(few.more.capacity() > 0);
    }

    #[test]
    fn a_list_with_no_place_of_its_own_still_keeps_everything() {
        let mut few: Few<u8, 0> = Few::new(0);
        assert!(few.is_empty());
        few.push(7);
        few.push(8);
        assert_eq!(few.as_slice(), [7, 8]);
    }
}
