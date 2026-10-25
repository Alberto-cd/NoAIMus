//! How strong a hand is, as `noaimus.agents.strength` and the expert compute it:
//! by enumerating the opposing hands as multisets of ranks, each weighted by the
//! number of ways of drawing it. The enumeration order and the arithmetic follow
//! the Python code, so the results are the same to the last bit.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::hands::{LANCES, Lance, bonus_of, has_juego, key_of};

/// How a hand fares against one random opposing hand in a lance; see `Odds` in
/// `noaimus.agents.strength`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Odds {
    pub win: f64,
    pub tie: f64,
    pub part: f64,
}

// What winning a lance is worth besides the bonuses of the hand, as `_STAKE` in
// the expert.
const STAKE: [f64; 5] = [2.0, 2.0, 1.0, 1.0, 2.0];

// The seat's share of its ties, by its distance from the mano.
pub const TIE_SHARES: [f64; 4] = [1.0, 0.5, 0.5, 0.0];

pub struct Tables {
    /// The ranks in the deck, lowest first, with how many cards have each.
    pub deck: Vec<(u8, u8)>,
    /// Every hand of four ranks, lowest first, in the order Python enumerates them.
    hands: Vec<[u8; 4]>,
    /// By size, every multiset of ranks that can be drawn, in the same order.
    draws: [Vec<Vec<u8>>; 5],
    odds: [HashMap<u16, Odds>; 5],
    /// By hand and by tie share as in `TIE_SHARES`, roughly the stones the hand
    /// brings in against two random opposing hands.
    worth: HashMap<(u16, u8), f64>,
}

fn pack(ranks: &[u8]) -> u16 {
    ranks.iter().fold(0, |key, &r| key << 4 | u16::from(r))
}

/// C(n, k), as Python's `math.comb`.
fn comb(n: u8, k: u8) -> u64 {
    if k > n {
        return 0;
    }
    (0..u64::from(k)).fold(1, |acc, i| acc * (u64::from(n) - i) / (i + 1))
}

/// Every multiset of `size` ranks, as `itertools.combinations_with_replacement`.
pub fn multisets(ranks: &[u8], size: usize) -> Vec<Vec<u8>> {
    if size == 0 {
        return vec![Vec::new()];
    }
    let mut result = Vec::new();
    for (i, &first) in ranks.iter().enumerate() {
        for mut rest in multisets(&ranks[i..], size - 1) {
            rest.insert(0, first);
            result.push(rest);
        }
    }
    result
}

/// The ways of drawing `drawn`, lowest first, from the cards `left` of each rank.
fn ways(drawn: &[u8], left: &[(u8, u8)]) -> u64 {
    let mut product = 1;
    let mut i = 0;
    while i < drawn.len() {
        let r = drawn[i];
        let n = drawn[i..].iter().take_while(|&&x| x == r).count();
        let have = left
            .iter()
            .find(|(rank, _)| *rank == r)
            .map_or(0, |&(_, c)| c);
        product *= comb(have, n as u8);
        i += n;
    }
    product
}

/// Remove `cards` from the counts of `deck`.
fn without(deck: &[(u8, u8)], cards: &[u8]) -> Vec<(u8, u8)> {
    deck.iter()
        .map(|&(r, n)| (r, n - cards.iter().filter(|&&c| c == r).count() as u8))
        .collect()
}

impl Tables {
    fn build(eight: bool) -> Self {
        let mut deck: Vec<(u8, u8)> = Vec::new();
        for card in 0..40u8 {
            let r = crate::cards::rank(card, eight);
            match deck.iter_mut().find(|(rank, _)| *rank == r) {
                Some(entry) => entry.1 += 1,
                None => deck.push((r, 1)),
            }
        }
        deck.sort_unstable();
        let distinct: Vec<u8> = deck.iter().map(|&(r, _)| r).collect();
        let hands: Vec<[u8; 4]> = multisets(&distinct, 4)
            .into_iter()
            .map(|h| [h[0], h[1], h[2], h[3]])
            .collect();
        let odds = LANCES.map(|lance| {
            // In punto, the hands with juego take no part.
            let keys: Vec<Option<u32>> = hands
                .iter()
                .map(|h| {
                    let juego = has_juego(h);
                    if lance == Lance::Punto && juego {
                        None
                    } else {
                        key_of(lance, h)
                    }
                })
                .collect();
            let mut table = HashMap::new();
            for (own, own_key) in hands.iter().zip(&keys) {
                let Some(own_key) = own_key else {
                    table.insert(pack(own), Odds::default());
                    continue;
                };
                let left = without(&deck, own);
                let (mut wins, mut ties, mut part, mut total) = (0u64, 0u64, 0u64, 0u64);
                for (other, key) in hands.iter().zip(&keys) {
                    let w = ways(other, &left);
                    total += w;
                    let Some(key) = key else { continue };
                    part += w;
                    if own_key > key {
                        wins += w;
                    } else if own_key == key {
                        ties += w;
                    }
                }
                let odds = Odds {
                    win: wins as f64 / part as f64,
                    tie: ties as f64 / part as f64,
                    part: part as f64 / total as f64,
                };
                table.insert(pack(own), odds);
            }
            table
        });
        let draws = [0, 1, 2, 3, 4].map(|size| multisets(&distinct, size));
        let mut tables = Self {
            deck,
            hands,
            draws,
            odds,
            worth: HashMap::new(),
        };
        let mut worth = HashMap::new();
        for hand in &tables.hands {
            for share in 0..3u8 {
                let value = tables.compute_worth(hand, [1.0, 0.5, 0.0][share as usize]);
                worth.insert((pack(hand), share), value);
            }
        }
        tables.worth = worth;
        tables
    }

    /// The odds of a hand of four ranks, lowest first.
    pub fn odds(&self, lance: Lance, ranks: &[u8]) -> Odds {
        self.odds[lance as usize][&pack(ranks)]
    }

    fn compute_worth(&self, ranks: &[u8], tie_share: f64) -> f64 {
        let mut total = 0.0;
        for lance in LANCES {
            let Odds { win, tie, part } = self.odds(lance, ranks);
            if part == 0.0 {
                continue;
            }
            let beats = win + tie_share * tie;
            let wins = if lance == Lance::Punto {
                // Punto is played only if neither opponent has juego.
                (part * beats).powi(2)
            } else {
                // An opponent without pares or juego is beaten in them.
                (1.0 - part * (1.0 - beats)).powi(2)
            };
            total += wins * (STAKE[lance as usize] + f64::from(bonus_of(lance, ranks)));
        }
        total
    }

    /// Roughly the stones a hand of four ranks, lowest first, brings in.
    pub fn worth(&self, ranks: &[u8], tie_share: f64) -> f64 {
        let share = if tie_share == 1.0 {
            0
        } else if tie_share == 0.5 {
            1
        } else {
            2
        };
        self.worth[&(pack(ranks), share)]
    }

    /// What the hand is worth on average once the thrown cards are replaced.
    pub fn prospect(&self, kept: &[u8], thrown: &[u8], tie_share: f64) -> f64 {
        let mut gone = kept.to_vec();
        gone.extend_from_slice(thrown);
        let left = without(&self.deck, &gone);
        let (mut worth, mut total) = (0.0, 0u64);
        for drawn in &self.draws[thrown.len()] {
            let w = ways(drawn, &left);
            total += w;
            let mut hand = kept.to_vec();
            hand.extend_from_slice(drawn);
            hand.sort_unstable();
            worth += w as f64 * self.worth(&hand, tie_share);
        }
        worth / total as f64
    }
}

/// The tables for the kings option, built the first time they are needed.
pub fn tables(eight: bool) -> &'static Tables {
    static TABLES: [OnceLock<Tables>; 2] = [OnceLock::new(), OnceLock::new()];
    TABLES[usize::from(eight)].get_or_init(|| Tables::build(eight))
}
