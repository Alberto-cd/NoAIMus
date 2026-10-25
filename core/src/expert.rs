//! The expert heuristic of `noaimus.agents.expert`, decision for decision: given
//! the same parameters and seed it picks the same actions. Search plays its
//! rollouts with it.
//!
//! It acts for the seat whose turn it is and reads only what that seat may know:
//! its own hand and the public state of the game.

use crate::cards::Hand;
use crate::game::{Action, Bet, Game, Phase};
use crate::hands::{Lance, pair_of, ranks, turn_order};
use crate::mt::Mt;
use crate::strength::{TIE_SHARES, tables};

/// The fields of `ExpertParameters`, in the same order.
pub const PARAMETERS: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub cut: f64,
    pub bet: f64,
    pub steal: f64,
    pub raise: f64,
    pub margin: f64,
    pub big_bet: f64,
    pub opens: f64,
    pub raises: f64,
    pub ordagos: f64,
    pub their_bluffs: f64,
    pub scale: f64,
    pub desperate: f64,
    pub ordago: f64,
    /// By lance, how often it bets with a hand it would otherwise pass with.
    pub bluff: [f64; 5],
}

impl Params {
    /// The values, in the order of `ExpertParameters`.
    pub fn values(&self) -> [f64; PARAMETERS] {
        let b = self.bluff;
        [
            self.cut,
            self.bet,
            self.steal,
            self.raise,
            self.margin,
            self.big_bet,
            self.opens,
            self.raises,
            self.ordagos,
            self.their_bluffs,
            self.scale,
            self.desperate,
            self.ordago,
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
        ]
    }

    pub fn from_values(v: &[f64; PARAMETERS]) -> Self {
        Self {
            cut: v[0],
            bet: v[1],
            steal: v[2],
            raise: v[3],
            margin: v[4],
            big_bet: v[5],
            opens: v[6],
            raises: v[7],
            ordagos: v[8],
            their_bluffs: v[9],
            scale: v[10],
            desperate: v[11],
            ordago: v[12],
            bluff: [v[13], v[14], v[15], v[16], v[17]],
        }
    }
}

#[derive(Clone)]
pub struct Expert {
    pub params: Params,
    rng: Mt,
}

impl Expert {
    pub fn new(params: Params, seed_key: &[u32]) -> Self {
        Self {
            params,
            rng: Mt::from_key(seed_key),
        }
    }

    /// The action of the seat whose turn it is.
    pub fn act(&mut self, game: &Game) -> Action {
        let (action, bluff) = policy(&self.params, game);
        // No number is drawn when it never bluffs.
        if bluff > 0.0 && self.rng.random() < bluff {
            return Action::Envido(2);
        }
        action
    }
}

/// What the expert would do, before it decides whether to bluff, and how often it
/// bluffs instead with an envido of 2.
pub fn policy(params: &Params, game: &Game) -> (Action, f64) {
    let seat = game.current_player().expect("someone is to act");
    let hand = game.hands[seat as usize];
    let eight = game.config.eight;
    let tie_share = TIE_SHARES[((seat + 4 - game.mano) % 4) as usize];
    match game.phase {
        Phase::Mus => {
            let held = ranks(hand.as_slice(), eight);
            let worth = tables(eight).worth(held.as_slice(), tie_share);
            let action = if worth >= params.cut {
                Action::NoMus
            } else {
                Action::Mus
            };
            (action, 0.0)
        }
        Phase::Discard => (discard(game, hand, tie_share), 0.0),
        _ => {
            let action = bet(game, seat, params);
            let lance = game.lance.expect("a lance is on");
            let bluffs = action == Action::Paso && game.is_legal(Action::Envido(2));
            (
                action,
                if bluffs {
                    params.bluff[lance as usize]
                } else {
                    0.0
                },
            )
        }
    }
}

fn discard(game: &Game, hand: Hand, tie_share: f64) -> Action {
    let eight = game.config.eight;
    let tables = tables(eight);
    let mut best = None;
    for action in game.legal_actions() {
        let Action::Discard(mask) = action else {
            continue;
        };
        let (mut kept, mut thrown) = (Hand::default(), Hand::default());
        for &card in hand.as_slice() {
            if mask & 1 << card != 0 {
                thrown.push(card);
            } else {
                kept.push(card);
            }
        }
        let value = tables.prospect(
            ranks(kept.as_slice(), eight).as_slice(),
            ranks(thrown.as_slice(), eight).as_slice(),
            tie_share,
        );
        // The first of the best, as Python's `max`.
        if best.is_none_or(|(_, top)| value > top) {
            best = Some((action, value));
        }
    }
    best.expect("a discard is legal").0
}

fn bet(game: &Game, seat: u8, p: &Params) -> Action {
    let target = i32::from(game.config.target);
    let ours = pair_of(seat) as usize;
    let need = target - i32::from(game.scores[ours]);
    let theirs = target - i32::from(game.scores[1 - ours]);
    let chance = chance(game, seat, p);
    let Some(bet) = game.bet else {
        if winning(need, theirs, p) <= p.desperate && chance >= p.ordago {
            return Action::Ordago;
        }
        let threshold = if speaks_last(game, seat) {
            p.steal
        } else {
            p.bet
        };
        return if chance >= threshold {
            Action::Envido(2)
        } else {
            Action::Paso
        };
    };
    let (stake, standing) = (f64::from(bet.stake), f64::from(bet.standing));
    if theirs <= i32::from(bet.standing) {
        // Declining hands them the game.
        return Action::Quiero;
    }
    if bet.ordago {
        let declined = winning(need, theirs - i32::from(bet.standing), p);
        return if chance >= declined {
            Action::Quiero
        } else {
            Action::NoQuiero
        };
    }
    if chance >= p.raise && stake < p.big_bet && game.is_legal(Action::Envido(2)) {
        return Action::Envido(2);
    }
    // Accepting wins or loses the stake; declining loses what stood before.
    let even = (stake - standing) / (2.0 * stake);
    if chance >= even + p.margin {
        Action::Quiero
    } else {
        Action::NoQuiero
    }
}

/// Whether the seat is in the lance: in pares and juego, only if it has them.
fn takes_part(game: &Game, seat: u8) -> bool {
    let declared = match game.lance {
        Some(Lance::Pares) => game.pares_declared,
        Some(Lance::Juego) => game.juego_declared,
        _ => None,
    };
    declared.is_none_or(|d| d[seat as usize])
}

/// The probability of beating every opponent in the lance.
fn chance(game: &Game, seat: u8, p: &Params) -> f64 {
    let lance = game.lance.expect("a lance is on");
    let eight = game.config.eight;
    let held = ranks(game.hands[seat as usize].as_slice(), eight);
    let odds = tables(eight).odds(lance, held.as_slice());
    let order = turn_order(game.mano);
    let position = |s: u8| order.iter().position(|&x| x == s);
    let mut chance = 1.0;
    for other in order {
        if pair_of(other) == pair_of(seat) || !takes_part(game, other) {
            continue;
        }
        let ahead = position(seat) < position(other);
        let mut beats = if ahead { odds.win + odds.tie } else { odds.win };
        if let Some(bet) = game.bet
            && other == bet.bettor
        {
            beats = against(bet, beats, p);
        }
        chance *= beats;
    }
    chance
}

/// The probability of beating a hand, given that its holder made the bet.
fn against(bet: Bet, beats: f64, p: &Params) -> f64 {
    let floor = if bet.ordago {
        p.ordagos
    } else if bet.standing > 1 {
        p.raises
    } else {
        p.opens
    };
    let made = (1.0 - floor) + p.their_bluffs * floor;
    if made == 0.0 {
        // Such a bet is never made, so whoever makes it cannot be beaten.
        return 0.0;
    }
    ((beats - floor).max(0.0) + p.their_bluffs * beats.min(floor)) / made
}

fn speaks_last(game: &Game, seat: u8) -> bool {
    let order = turn_order(game.mano);
    let at = order.iter().position(|&s| s == seat).expect("a seat");
    !order[at + 1..].iter().any(|&s| takes_part(game, s))
}

/// A rough probability of winning the game, from the stones each pair needs.
fn winning(need: i32, theirs: i32, p: &Params) -> f64 {
    1.0 / (1.0 + (f64::from(need - theirs) / p.scale).exp())
}
