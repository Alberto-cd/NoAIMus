//! Hand comparison for the four lances, as in `noaimus.engine.hands`.

use crate::cards::{Card, Stack, rank, value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Lance {
    Grande = 0,
    Chica = 1,
    Pares = 2,
    Juego = 3,
    Punto = 4,
}

pub const LANCES: [Lance; 5] = [
    Lance::Grande,
    Lance::Chica,
    Lance::Pares,
    Lance::Juego,
    Lance::Punto,
];

// Juego totals from worst to best.
const JUEGO_ORDER: [u8; 8] = [33, 34, 35, 36, 37, 40, 32, 31];

pub fn turn_order(first: u8) -> [u8; 4] {
    [first, (first + 1) % 4, (first + 2) % 4, (first + 3) % 4]
}

pub fn pair_of(seat: u8) -> u8 {
    seat % 2
}

pub fn points(hand: &[Card], eight: bool) -> u8 {
    hand.iter().map(|&card| value(card, eight)).sum()
}

/// The hand's ranks, lowest first. Everything a lance looks at follows from them.
pub fn ranks(hand: &[Card], eight: bool) -> Ranks {
    let mut ranks = Ranks::default();
    for &card in hand {
        ranks.push(rank(card, eight));
    }
    ranks.as_mut_slice().sort_unstable();
    ranks
}

pub type Ranks = Stack<4>;

fn rank_points(ranks: &[u8]) -> u8 {
    ranks.iter().map(|&r| r.min(10)).sum()
}

/// The pares combination, 1 to 3 as in `ParesKind`, with the ranks that form it,
/// highest first; the second rank is 0 unless the hand holds duples.
pub fn pares(ranks: &[u8]) -> Option<(u8, u8, u8)> {
    let mut counts = [0u8; 13];
    for &r in ranks {
        counts[r as usize] += 1;
    }
    let mut paired = (1..13u8).rev().filter(|&r| counts[r as usize] >= 2);
    let high = paired.next()?;
    if let Some(low) = paired.next() {
        return Some((3, high, low));
    }
    Some(match counts[high as usize] {
        4 => (3, high, high),
        3 => (2, high, 0),
        _ => (1, high, 0),
    })
}

/// Whether a hand of these ranks has juego.
pub fn has_juego(ranks: &[u8]) -> bool {
    rank_points(ranks) >= 31
}

/// How good a hand of these ranks, lowest first, is in the lance: the greater
/// key wins, as Python's tuple keys compare. None if the hand takes no part.
pub fn key_of(lance: Lance, ranks: &[u8]) -> Option<u32> {
    let pack = |digits: &mut dyn Iterator<Item = u8>| {
        digits.fold(0u32, |key, digit| key << 4 | u32::from(digit))
    };
    match lance {
        Lance::Grande => Some(pack(&mut ranks.iter().rev().copied())),
        Lance::Chica => Some(pack(&mut ranks.iter().map(|&r| 15 - r))),
        Lance::Pares => {
            pares(ranks).map(|(kind, high, low)| pack(&mut [kind, high, low].into_iter()))
        }
        Lance::Juego => {
            let total = rank_points(ranks);
            JUEGO_ORDER
                .iter()
                .position(|&t| t == total)
                .map(|i| i as u32)
        }
        Lance::Punto => Some(u32::from(rank_points(ranks))),
    }
}

/// The stones a hand of these ranks is worth to the pair that wins the lance.
pub fn bonus_of(lance: Lance, ranks: &[u8]) -> u16 {
    match lance {
        Lance::Pares => pares(ranks).map_or(0, |(kind, _, _)| u16::from(kind)),
        Lance::Juego => match rank_points(ranks) {
            31 => 3,
            total if total > 31 => 2,
            _ => 0,
        },
        _ => 0,
    }
}

pub fn lance_key(lance: Lance, hand: &[Card], eight: bool) -> Option<u32> {
    key_of(lance, ranks(hand, eight).as_slice())
}

pub fn lance_bonus(lance: Lance, hand: &[Card], eight: bool) -> u16 {
    bonus_of(lance, ranks(hand, eight).as_slice())
}

/// The seat with the best hand in the lance, ties going to the one nearest the
/// mano, or None if no hand takes part.
pub fn lance_winner<H: AsRef<[Card]>>(
    lance: Lance,
    hands: &[H; 4],
    mano: u8,
    eight: bool,
) -> Option<u8> {
    let mut winner = None;
    let mut best = None;
    for seat in turn_order(mano) {
        let key = lance_key(lance, hands[seat as usize].as_ref(), eight);
        if key.is_some() && (best.is_none() || key > best) {
            winner = Some(seat);
            best = key;
        }
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;

    // Cards of oros by number; enough for keys, which ignore suits.
    fn hand(numbers: [u8; 4]) -> Vec<Card> {
        let mut used = [0u8; 13];
        numbers
            .iter()
            .map(|&n| {
                let index = crate::cards::NUMBERS.iter().position(|&m| m == n).unwrap() as u8;
                let suit = used[n as usize];
                used[n as usize] += 1;
                suit * 10 + index
            })
            .collect()
    }

    #[test]
    fn duples_beat_medias_and_kings_beat_lower_duples() {
        let medias = lance_key(Lance::Pares, &hand([12, 12, 12, 1]), true);
        let duples = lance_key(Lance::Pares, &hand([4, 4, 5, 5]), true);
        let kings = lance_key(Lance::Pares, &hand([12, 12, 1, 1]), true);
        assert!(duples > medias);
        assert!(kings > duples);
    }

    #[test]
    fn thirty_one_is_the_best_juego() {
        let best = lance_key(Lance::Juego, &hand([12, 11, 10, 1]), false);
        let forty = lance_key(Lance::Juego, &hand([12, 11, 10, 12]), false);
        assert!(best > forty);
        assert_eq!(lance_key(Lance::Juego, &hand([7, 7, 6, 5]), false), None);
    }

    #[test]
    fn chica_prefers_low_cards() {
        let low = lance_key(Lance::Chica, &hand([1, 1, 4, 5]), false);
        let high = lance_key(Lance::Chica, &hand([1, 4, 4, 5]), false);
        assert!(low > high);
    }
}
