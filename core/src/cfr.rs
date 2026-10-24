//! Counterfactual regret minimisation on an abstraction of one hand.
//!
//! The abstract game is the real hand with fewer choices: at most one mus round,
//! after which the hand is cut; discards made as the expert makes them; bets of 2
//! stones only, raised at most once in a lance; órdago, quiero and no quiero as
//! they are. Every abstract action is a legal action of the real game, so a policy
//! for the abstraction plays the real game as it is.
//!
//! Each seat has its own information sets, built from its own cards only: its
//! seat from the mano, the score, and in the mus round what its hand is worth and
//! how many asked for mus before it; in a lance, how strong its hand is there, who
//! else takes part, the moves of the lance so far and what earlier lances left in
//! the pot. The abstraction forgets the rest, so it does not recall perfectly.
//!
//! A hand is scored by the chance of winning the game from the score it leaves,
//! from a score drawn at random for each hand, so the policy plays for the game.
//! Partners share that score, and opponents have its complement.
//!
//! Training is external-sampling Monte Carlo CFR with regret matching+: in each
//! iteration one seat explores all its actions, and the other three play the
//! current strategy, the hand and the score drawn at random.

use std::collections::HashMap;
use std::io::{Read, Write};

use crate::expert::{Params, policy};
use crate::game::{Action, Config, Game, Phase};
use crate::hands::{Lance, pair_of, ranks};
use crate::mt::Mt;
use crate::strength::{TIE_SHARES, tables};
use crate::table::{WinTable, win_table};
use crate::world::Move;

/// The actions of the abstract game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Abstract {
    Mus = 0,
    NoMus = 1,
    Paso = 2,
    Bet = 3,
    Ordago = 4,
    Quiero = 5,
    NoQuiero = 6,
}

pub const KINDS: usize = 7;
const ALL: [Abstract; KINDS] = [
    Abstract::Mus,
    Abstract::NoMus,
    Abstract::Paso,
    Abstract::Bet,
    Abstract::Ordago,
    Abstract::Quiero,
    Abstract::NoQuiero,
];

// A bet is raised at most once in a lance: from a stake of 4, no more envidos.
const MAX_STAKE: u16 = 4;

impl Abstract {
    pub fn action(self) -> Action {
        match self {
            Abstract::Mus => Action::Mus,
            Abstract::NoMus => Action::NoMus,
            Abstract::Paso => Action::Paso,
            Abstract::Bet => Action::Envido(2),
            Abstract::Ordago => Action::Ordago,
            Abstract::Quiero => Action::Quiero,
            Abstract::NoQuiero => Action::NoQuiero,
        }
    }

    /// What a real action counts as in a lance's history: a bet of any size is a
    /// bet. A discard is no choice of the abstraction.
    pub fn of(action: Action) -> Option<Self> {
        Some(match action {
            Action::Mus => Abstract::Mus,
            Action::NoMus => Abstract::NoMus,
            Action::Paso => Abstract::Paso,
            Action::Envido(_) => Abstract::Bet,
            Action::Ordago => Abstract::Ordago,
            Action::Quiero => Abstract::Quiero,
            Action::NoQuiero => Abstract::NoQuiero,
            Action::Discard(_) => return None,
        })
    }
}

/// The abstract actions open to the player to act. `mus_rounds` is how many mus
/// rounds were played before this one: after one, the hand is cut.
pub fn choices(game: &Game, mus_rounds: usize) -> Vec<Abstract> {
    match game.phase {
        Phase::Mus if mus_rounds == 0 => vec![Abstract::Mus, Abstract::NoMus],
        Phase::Mus => vec![Abstract::NoMus],
        Phase::Betting => ALL
            .iter()
            .copied()
            .filter(|a| match a {
                Abstract::Bet => {
                    game.bet.is_none_or(|b| !b.ordago && b.stake < MAX_STAKE)
                        && game.is_legal(Action::Envido(2))
                }
                Abstract::Mus | Abstract::NoMus => false,
                other => game.is_legal(other.action()),
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn band(need: u16) -> u64 {
    match need {
        0..=5 => 0,
        6..=15 => 1,
        _ => 2,
    }
}

/// The information set of the seat to act, from the moves of the current round.
pub fn key(game: &Game, moves: &[Move], mus_rounds: usize) -> u64 {
    let seat = game.current_player().expect("someone is to act");
    let eight = game.config.eight;
    let target = game.config.target;
    let position = u64::from((seat + 4 - game.mano) % 4);
    let ours = pair_of(seat) as usize;
    let score = band(target - game.scores[ours]) * 3 + band(target - game.scores[1 - ours]);
    let held = ranks(game.hands[seat as usize].as_slice(), eight);
    let base = position << 1 | score << 3;
    match game.phase {
        Phase::Mus => {
            let share = TIE_SHARES[position as usize];
            let worth = tables(eight).worth(held.as_slice(), share).floor().min(9.0) as u64;
            let asked = moves.iter().filter(|m| m.1 == Action::Mus).count() as u64;
            base | worth << 7 | asked << 11 | (mus_rounds.min(1) as u64) << 14
        }
        _ => {
            let lance = game.lance.expect("a lance is on");
            let odds = tables(eight).odds(lance, held.as_slice());
            let strength = ((odds.win + odds.tie / 2.0) * 8.0).floor().min(7.0) as u64;
            let declared = match lance {
                Lance::Pares => game.pares_declared,
                Lance::Juego => game.juego_declared,
                _ => None,
            };
            // Who else takes part: the partner, the next seat and the one before.
            let pattern = declared.map_or(7, |d| {
                [2, 1, 3].iter().enumerate().fold(0, |m, (i, &off)| {
                    m | u64::from(d[((seat + off) % 4) as usize]) << i
                })
            });
            let pot: u16 = game.pots.iter().flatten().sum();
            let pot = match pot {
                0..=1 => 0,
                2..=4 => 1,
                _ => 2,
            };
            let mut sequence = 0u64;
            let mut length = 0u64;
            for &(mover, action, at) in moves {
                if at != Some(lance) {
                    continue;
                }
                let Some(kind) = Abstract::of(action) else {
                    continue;
                };
                // Whose move it was, as the seat sees it: its pair's or the others'.
                let side = u64::from(pair_of(mover) != pair_of(seat));
                if length < 7 {
                    sequence |= (kind as u64 * 2 + side) << (4 * length);
                }
                length += 1;
            }
            1 | base
                | (lance as u64) << 7
                | strength << 10
                | pattern << 13
                | pot << 16
                | length.min(7) << 18
                | sequence << 21
        }
    }
}

/// Regrets and the strategy summed over the iterations, by abstract action.
#[derive(Clone, Copy, Default)]
struct Node {
    regrets: [f64; KINDS],
    sums: [f64; KINDS],
}

/// The strategy of regret matching: in proportion to the positive regrets, or
/// even if none is positive.
fn matched(regrets: &[f64; KINDS], open: &[Abstract]) -> [f64; KINDS] {
    let mut strategy = [0.0; KINDS];
    let total: f64 = open.iter().map(|&a| regrets[a as usize].max(0.0)).sum();
    for &a in open {
        strategy[a as usize] = if total > 0.0 {
            regrets[a as usize].max(0.0) / total
        } else {
            1.0 / open.len() as f64
        };
    }
    strategy
}

/// A strategy for the abstract game: by information set, the probability of each
/// abstract action. Information sets it has never met are played evenly.
#[derive(Clone, Default)]
pub struct Policy {
    pub strategy: HashMap<u64, [f32; KINDS]>,
}

impl Policy {
    /// The probabilities of the open actions at the information set, or None if
    /// the policy has never met it.
    pub fn get(&self, key: u64, open: &[Abstract]) -> Option<[f64; KINDS]> {
        let found = self.strategy.get(&key)?;
        let total: f64 = open.iter().map(|&a| f64::from(found[a as usize])).sum();
        if total <= 0.0 {
            return None;
        }
        let mut p = [0.0; KINDS];
        for &a in open {
            p[a as usize] = f64::from(found[a as usize]) / total;
        }
        Some(p)
    }

    fn play(&self, key: u64, open: &[Abstract]) -> [f64; KINDS] {
        self.get(key, open)
            .unwrap_or_else(|| matched(&[0.0; KINDS], open))
    }

    /// Write the policy: a count, then per information set its key and the
    /// probability of each abstract action, rounded to 1/255.
    pub fn save(&self, out: &mut impl Write) -> std::io::Result<()> {
        let mut keys: Vec<&u64> = self.strategy.keys().collect();
        keys.sort_unstable();
        out.write_all(b"NOAIMUS-CFR1")?;
        out.write_all(&(keys.len() as u64).to_le_bytes())?;
        for key in keys {
            out.write_all(&key.to_le_bytes())?;
            let p = self.strategy[key];
            let bytes: Vec<u8> = p.iter().map(|&x| (x * 255.0).round() as u8).collect();
            out.write_all(&bytes)?;
        }
        Ok(())
    }

    pub fn load(input: &mut impl Read) -> std::io::Result<Self> {
        let invalid = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 12];
        input.read_exact(&mut magic)?;
        if &magic != b"NOAIMUS-CFR1" {
            return Err(invalid("not a CFR policy"));
        }
        let mut count = [0u8; 8];
        input.read_exact(&mut count)?;
        let mut strategy = HashMap::new();
        for _ in 0..u64::from_le_bytes(count) {
            let mut key = [0u8; 8];
            input.read_exact(&mut key)?;
            let mut p = [0u8; KINDS];
            input.read_exact(&mut p)?;
            strategy.insert(u64::from_le_bytes(key), p.map(|b| f32::from(b) / 255.0));
        }
        Ok(Self { strategy })
    }
}

/// A hand being played in the abstract game, with what the keys need.
#[derive(Clone)]
struct Hand {
    game: Game,
    moves: Vec<Move>,
    mus_rounds: usize,
    number: u32,
}

impl Hand {
    fn over(&self) -> bool {
        self.game.current_player().is_none() || self.game.hand_number != self.number
    }

    fn step(&mut self, action: Action) {
        let seat = self.game.current_player().expect("someone is to act");
        self.moves.push((seat, action, self.game.lance));
        let discarding = self.game.phase == Phase::Discard;
        self.game
            .step(action)
            .expect("the abstraction plays legal actions");
        // When everyone has drawn, the mus is asked again and the round's moves
        // start afresh.
        if discarding && self.game.phase == Phase::Mus {
            self.moves.clear();
            self.mus_rounds += 1;
        }
    }
}

/// How a hand is drawn and scored.
pub struct Rules {
    pub eight: bool,
    pub target: u16,
    /// The expert whose discards the abstraction plays, and whose table of
    /// winning chances scores the hands.
    pub params: Params,
    table: &'static WinTable,
}

impl Rules {
    pub fn new(eight: bool, target: u16, params: Params) -> Self {
        Self {
            eight,
            target,
            params,
            table: win_table(eight, target, &params),
        }
    }

    /// A hand from a random deal, score and mano.
    fn deal(&self, rng: &mut Mt) -> Hand {
        let scores = [
            rng.below(u32::from(self.target)) as u16,
            rng.below(u32::from(self.target)) as u16,
        ];
        let config = Config {
            eight: self.eight,
            target: self.target,
            starting_score: scores,
            starting_mano: Some(rng.below(4) as u8),
        };
        let game = Game::new(config, &[rng.next_u32(), rng.next_u32()], None);
        Hand {
            game,
            moves: Vec::new(),
            mus_rounds: 0,
            number: 0,
        }
    }

    /// What the hand, once over, is worth to pair 0: its chance of winning.
    fn value(&self, hand: &Hand) -> f64 {
        let game = &hand.game;
        match game.winner {
            Some(0) => 1.0,
            Some(_) => 0.0,
            None => self
                .table
                .chance(game.scores[0], game.scores[1], pair_of(game.mano) == 0),
        }
    }

    fn discard(&self, hand: &mut Hand) {
        let (action, _) = policy(&self.params, &hand.game);
        hand.step(action);
    }
}

/// External-sampling Monte Carlo CFR on the abstract game.
pub struct Trainer {
    pub rules: Rules,
    nodes: HashMap<u64, Node>,
    pub iterations: u64,
    rng: Mt,
}

impl Trainer {
    pub fn new(rules: Rules, seed_key: &[u32]) -> Self {
        Self {
            rules,
            nodes: HashMap::new(),
            iterations: 0,
            rng: Mt::from_key(seed_key),
        }
    }

    pub fn infosets(&self) -> usize {
        self.nodes.len()
    }

    pub fn train(&mut self, iterations: u64) {
        for _ in 0..iterations {
            let traverser = (self.iterations % 4) as u8;
            let hand = self.rules.deal(&mut self.rng);
            self.traverse(hand, traverser);
            self.iterations += 1;
        }
    }

    /// The value of the hand to the traverser's pair, under the current strategy.
    fn traverse(&mut self, mut hand: Hand, traverser: u8) -> f64 {
        loop {
            if hand.over() {
                let value = self.rules.value(&hand);
                return if pair_of(traverser) == 0 {
                    value
                } else {
                    1.0 - value
                };
            }
            if hand.game.phase == Phase::Discard {
                self.rules.discard(&mut hand);
                continue;
            }
            let open = choices(&hand.game, hand.mus_rounds);
            if open.len() == 1 {
                hand.step(open[0].action());
                continue;
            }
            let seat = hand.game.current_player().expect("someone is to act");
            let key = key(&hand.game, &hand.moves, hand.mus_rounds);
            let node = self.nodes.entry(key).or_default();
            let strategy = matched(&node.regrets, &open);
            if seat != traverser {
                // The others play the current strategy, and it counts towards
                // their average.
                for &a in &open {
                    node.sums[a as usize] += strategy[a as usize];
                }
                let chosen = sample(&strategy, &open, &mut self.rng);
                hand.step(chosen.action());
                continue;
            }
            let mut values = [0.0; KINDS];
            let mut mean = 0.0;
            for &a in &open {
                let mut next = hand.clone();
                next.step(a.action());
                values[a as usize] = self.traverse(next, traverser);
                mean += strategy[a as usize] * values[a as usize];
            }
            let node = self.nodes.get_mut(&key).expect("the node was made above");
            for &a in &open {
                let regret = &mut node.regrets[a as usize];
                *regret = (*regret + values[a as usize] - mean).max(0.0);
            }
            return mean;
        }
    }

    /// The average strategy so far.
    pub fn policy(&self) -> Policy {
        let strategy = self
            .nodes
            .iter()
            .filter_map(|(&key, node)| {
                let total: f64 = node.sums.iter().sum();
                (total > 0.0).then(|| (key, node.sums.map(|s| (s / total) as f32)))
            })
            .collect();
        Policy { strategy }
    }
}

fn sample(strategy: &[f64; KINDS], open: &[Abstract], rng: &mut Mt) -> Abstract {
    let mut point = rng.random();
    for &a in open {
        point -= strategy[a as usize];
        if point < 0.0 {
            return a;
        }
    }
    *open.last().expect("an action is open")
}

/// Estimate how much a pair could gain against `policy` by playing otherwise in
/// the abstract game. A best response for each pair in turn is trained by CFR,
/// `iterations` hands long, against the policy held fixed, and then plays `hands`
/// hands against it; the estimate is how far the two pairs' chances of winning
/// add up above 1. A best response in the same abstraction, trained for a while,
/// can only find part of what an exact one would: the estimate is a lower bound.
pub fn exploitability(
    rules: &Rules,
    policy: &Policy,
    iterations: u64,
    hands: u32,
    seed_key: &[u32],
) -> [f64; 2] {
    let mut rng = Mt::from_key(seed_key);
    [0u8, 1].map(|pair| {
        let mut responder = Responder {
            rules,
            fixed: policy,
            pair,
            nodes: HashMap::new(),
        };
        for i in 0..iterations {
            let traverser = pair + 2 * (i % 2) as u8;
            let hand = rules.deal(&mut rng);
            responder.traverse(hand, traverser, &mut rng);
        }
        let response = responder.policy();
        let mut total = 0.0;
        for _ in 0..hands {
            let mut hand = rules.deal(&mut rng);
            while !hand.over() {
                if hand.game.phase == Phase::Discard {
                    rules.discard(&mut hand);
                    continue;
                }
                let open = choices(&hand.game, hand.mus_rounds);
                let seat = hand.game.current_player().expect("someone is to act");
                let key = key(&hand.game, &hand.moves, hand.mus_rounds);
                let p = if pair_of(seat) == pair {
                    response.play(key, &open)
                } else {
                    policy.play(key, &open)
                };
                hand.step(sample(&p, &open, &mut rng).action());
            }
            let value = rules.value(&hand);
            total += if pair == 0 { value } else { 1.0 - value };
        }
        total / f64::from(hands)
    })
}

/// CFR for one pair against a policy held fixed: a best response.
struct Responder<'a> {
    rules: &'a Rules,
    fixed: &'a Policy,
    pair: u8,
    nodes: HashMap<u64, Node>,
}

impl Responder<'_> {
    fn traverse(&mut self, mut hand: Hand, traverser: u8, rng: &mut Mt) -> f64 {
        loop {
            if hand.over() {
                let value = self.rules.value(&hand);
                return if self.pair == 0 { value } else { 1.0 - value };
            }
            if hand.game.phase == Phase::Discard {
                self.rules.discard(&mut hand);
                continue;
            }
            let open = choices(&hand.game, hand.mus_rounds);
            if open.len() == 1 {
                hand.step(open[0].action());
                continue;
            }
            let seat = hand.game.current_player().expect("someone is to act");
            let key = key(&hand.game, &hand.moves, hand.mus_rounds);
            if pair_of(seat) != self.pair {
                let p = self.fixed.play(key, &open);
                hand.step(sample(&p, &open, rng).action());
                continue;
            }
            let node = self.nodes.entry(key).or_default();
            let strategy = matched(&node.regrets, &open);
            if seat != traverser {
                for &a in &open {
                    node.sums[a as usize] += strategy[a as usize];
                }
                hand.step(sample(&strategy, &open, rng).action());
                continue;
            }
            let mut values = [0.0; KINDS];
            let mut mean = 0.0;
            for &a in &open {
                let mut next = hand.clone();
                next.step(a.action());
                values[a as usize] = self.traverse(next, traverser, rng);
                mean += strategy[a as usize] * values[a as usize];
            }
            let node = self.nodes.get_mut(&key).expect("the node was made above");
            for &a in &open {
                node.sums[a as usize] += strategy[a as usize];
                let regret = &mut node.regrets[a as usize];
                *regret = (*regret + values[a as usize] - mean).max(0.0);
            }
            return mean;
        }
    }

    /// The response as it ends up: at each information set, the action with the
    /// most regret, its sum of counterfactual gains over its average. Against a
    /// policy held fixed, the best action is pure.
    fn policy(&self) -> Policy {
        let strategy = self
            .nodes
            .iter()
            .filter_map(|(&key, node)| {
                let best = (0..KINDS)
                    .filter(|&a| node.sums[a] > 0.0)
                    .max_by(|&a, &b| node.regrets[a].total_cmp(&node.regrets[b]))?;
                let mut p = [0.0; KINDS];
                p[best] = 1.0;
                Some((key, p))
            })
            .collect();
        Policy { strategy }
    }
}

/// What the seat to act would play from the policy, given what it sees: None if
/// the abstraction has no choice to make here, for a discard, or the policy
/// has never met the information set.
pub fn decide(
    policy: &Policy,
    game: &Game,
    moves: &[Move],
    mus_rounds: usize,
    rng: &mut Mt,
) -> Option<Action> {
    if game.phase == Phase::Discard {
        return None;
    }
    let open = choices(game, mus_rounds);
    if open.len() == 1 {
        return Some(open[0].action());
    }
    let key = key(game, moves, mus_rounds);
    let p = policy.get(key, &open)?;
    Some(sample(&p, &open, rng).action())
}
