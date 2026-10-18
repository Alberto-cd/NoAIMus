//! The Spanish deck. A card is its index in Python's `full_deck()`: ten numbers per
//! suit, suits in the order oros, copas, espadas, bastos.

pub type Card = u8;

pub const DECK: usize = 40;
pub const NUMBERS: [u8; 10] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12];

pub fn number(card: Card) -> u8 {
    NUMBERS[(card % 10) as usize]
}

/// The card's rank for grande, chica and pares; with `eight` kings, 3s are kings
/// and 2s are aces.
pub fn rank(card: Card, eight: bool) -> u8 {
    match (number(card), eight) {
        (3, true) => 12,
        (2, true) => 1,
        (n, _) => n,
    }
}

/// The card's point value for juego and punto.
pub fn value(card: Card, eight: bool) -> u8 {
    rank(card, eight).min(10)
}

/// Where the card goes when Python sorts discards by suit name, then number.
pub fn pile_order(card: Card) -> u8 {
    // Suits by name: bastos, copas, espadas, oros.
    const BY_NAME: [u8; 4] = [3, 1, 2, 0];
    BY_NAME[(card / 10) as usize] * 10 + card % 10
}

/// A short list of cards or seats that can be copied without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stack<const C: usize> {
    items: [u8; C],
    len: u8,
}

impl<const C: usize> Default for Stack<C> {
    fn default() -> Self {
        Self {
            items: [0; C],
            len: 0,
        }
    }
}

impl<const C: usize> Stack<C> {
    pub fn from_slice(items: &[u8]) -> Self {
        let mut stack = Self::default();
        for &item in items {
            stack.push(item);
        }
        stack
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.items[..self.len as usize]
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, item: u8) {
        self.items[self.len as usize] = item;
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.items[self.len as usize])
    }

    pub fn first(&self) -> Option<u8> {
        self.as_slice().first().copied()
    }

    pub fn remove_first(&mut self) {
        self.items.copy_within(1..self.len as usize, 0);
        self.len -= 1;
    }

    pub fn contains(&self, item: u8) -> bool {
        self.as_slice().contains(&item)
    }

    pub fn retain(&mut self, keep: impl Fn(u8) -> bool) {
        let mut kept = Self::default();
        for &item in self.as_slice() {
            if keep(item) {
                kept.push(item);
            }
        }
        *self = kept;
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.items[..self.len as usize]
    }
}

impl<const C: usize> AsRef<[u8]> for Stack<C> {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

pub type Hand = Stack<4>;
