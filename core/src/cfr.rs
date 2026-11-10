//! Counterfactual regret minimisation on an abstraction of one hand.
//!
//! The abstract game is the real hand with fewer choices: at most two mus rounds,
//! after which the hand is cut; discards made as the expert makes them; bets of 2
//! or 5 stones, raised at most once in a lance; órdago, quiero and no quiero as
//! they are. Every abstract action is a legal action of the real game, so a policy
//! for the abstraction plays the real game as it is. This is the second version of
//! the abstraction; docs/STRATEGIES.md describes both, and what the first taught.
//!
//! Each seat has its own information sets, built from its own cards only: its
//! seat from the mano, the score, and in the mus round what its hand is worth, how
//! many asked for mus before it and how many rounds went before; in a lance, how
//! strong its hand is there, who else takes part, the bets of the lance so far,
//! what its partner did in it and which pair cut the mus. The abstraction forgets
//! the rest, so it does not recall perfectly.
//!
//! A hand is scored by the chance of winning the game from the score it leaves,
//! from a score drawn at random for each hand, so the policy plays for the game.
//! Partners share that score, and opponents have its complement.
//!
//! Training is external-sampling Monte Carlo CFR with regret matching+: in each
//! hand one seat explores all its actions, and the other three play the current
//! strategy, the hand and the score drawn at random. Hands are played in batches,
//! all against the strategy as it stood when the batch began, in chunks that run
//! side by side and whose updates are added in the order of the chunks; each hand
//! is drawn from its own number. So a run is the same on any number of threads.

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
    BigBet = 4,
    Ordago = 5,
    Quiero = 6,
    NoQuiero = 7,
}

pub const KINDS: usize = 8;
const ALL: [Abstract; KINDS] = [
    Abstract::Mus,
    Abstract::NoMus,
    Abstract::Paso,
    Abstract::Bet,
    Abstract::BigBet,
    Abstract::Ordago,
    Abstract::Quiero,
    Abstract::NoQuiero,
];

impl Abstract {
    pub fn action(self) -> Action {
        match self {
            Abstract::Mus => Action::Mus,
            Abstract::NoMus => Action::NoMus,
            Abstract::Paso => Action::Paso,
            Abstract::Bet => Action::Envido(2),
            Abstract::BigBet => Action::Envido(5),
            Abstract::Ordago => Action::Ordago,
            Abstract::Quiero => Action::Quiero,
            Abstract::NoQuiero => Action::NoQuiero,
        }
    }

    fn bets(self) -> bool {
        matches!(self, Abstract::Bet | Abstract::BigBet | Abstract::Ordago)
    }
}

/// The versions of the abstraction. Every one stays playable: a policy file
/// says which it was made for. docs/STRATEGIES.md describes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Abstraction {
    /// One mus round; bets of 2, raised once; 8 strength bands; the lance's whole
    /// sequence of moves and what earlier lances left in the pot.
    V1,
    /// Two mus rounds; bets of 2 and 5, raised once; 16 strength bands in grande
    /// and chica; the lance's bets, the partner's move and which pair cut the mus.
    V2,
    /// Version 2, with what earlier lances left in the pot and which pairs bet in
    /// them, which version 2 leaves out to stay small.
    Full,
}

// The abstract actions as a version 1 policy file stores them, in its order.
const V1_STORED: [Abstract; 7] = [
    Abstract::Mus,
    Abstract::NoMus,
    Abstract::Paso,
    Abstract::Bet,
    Abstract::Ordago,
    Abstract::Quiero,
    Abstract::NoQuiero,
];

impl Abstraction {
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "v1" => Some(Abstraction::V1),
            "v2" => Some(Abstraction::V2),
            "full" => Some(Abstraction::Full),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Abstraction::V1 => "v1",
            Abstraction::V2 => "v2",
            Abstraction::Full => "full",
        }
    }

    /// What a policy file for this version starts with.
    fn magic(self) -> &'static [u8; 12] {
        match self {
            Abstraction::V1 => b"NOAIMUS-CFR1",
            Abstraction::V2 => b"NOAIMUS-CFR2",
            Abstraction::Full => b"NOAIMUS-CFR3",
        }
    }

    /// The abstract actions a policy file stores, in its order.
    fn stored(self) -> &'static [Abstract] {
        match self {
            Abstraction::V1 => &V1_STORED,
            _ => &ALL,
        }
    }

    /// The mus is asked for in at most this many rounds; in the next the hand is
    /// cut.
    fn mus_rounds(self) -> usize {
        match self {
            Abstraction::V1 => 1,
            _ => 2,
        }
    }

    /// What a real action counts as in a lance's history. In version 1 every bet
    /// is a bet; later, a bet of 2 or 3 stones is a bet and a larger one a big
    /// bet. A discard is no choice of the abstraction.
    pub fn of(self, action: Action) -> Option<Abstract> {
        Some(match action {
            Action::Mus => Abstract::Mus,
            Action::NoMus => Abstract::NoMus,
            Action::Paso => Abstract::Paso,
            Action::Envido(_) if self == Abstraction::V1 => Abstract::Bet,
            Action::Envido(n) if n < 4 => Abstract::Bet,
            Action::Envido(_) => Abstract::BigBet,
            Action::Ordago => Abstract::Ordago,
            Action::Quiero => Abstract::Quiero,
            Action::NoQuiero => Abstract::NoQuiero,
            Action::Discard(_) => return None,
        })
    }

    /// Whether a bet can still be made or raised in the lance under way: one bet
    /// and one raise at most.
    fn raising(self, game: &Game, moves: &[Move]) -> bool {
        let Some(bet) = game.bet else {
            return true;
        };
        if bet.ordago {
            return false;
        }
        match self {
            // From a stake of 4, no more envidos.
            Abstraction::V1 => bet.stake < 4,
            _ => {
                let bets = moves
                    .iter()
                    .filter(|m| m.2.is_some() && m.2 == game.lance)
                    .filter(|m| matches!(self.of(m.1), Some(Abstract::Bet | Abstract::BigBet)))
                    .count();
                bets < 2
            }
        }
    }
}

/// The abstract actions open to the player to act, from the moves of the round
/// and how many mus rounds went before it.
pub fn choices(
    abstraction: Abstraction,
    game: &Game,
    moves: &[Move],
    mus_rounds: usize,
) -> Vec<Abstract> {
    match game.phase {
        Phase::Mus if mus_rounds < abstraction.mus_rounds() => {
            vec![Abstract::Mus, Abstract::NoMus]
        }
        Phase::Mus => vec![Abstract::NoMus],
        Phase::Betting => {
            let raising = abstraction.raising(game, moves);
            abstraction
                .stored()
                .iter()
                .copied()
                .filter(|a| match a {
                    Abstract::Bet | Abstract::BigBet => raising && game.is_legal(a.action()),
                    Abstract::Mus | Abstract::NoMus => false,
                    other => game.is_legal(other.action()),
                })
                .collect()
        }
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
pub fn key(abstraction: Abstraction, game: &Game, moves: &[Move], mus_rounds: usize) -> u64 {
    let seat = game.current_player().expect("someone is to act");
    let eight = game.config.eight;
    let target = game.config.target;
    let position = u64::from((seat + 4 - game.mano) % 4);
    let ours = pair_of(seat) as usize;
    let score = band(target - game.scores[ours]) * 3 + band(target - game.scores[1 - ours]);
    let held = ranks(game.hands[seat as usize].as_slice(), eight);
    let base = position << 1 | score << 3;
    // Whose move it was, as the seat sees it: its pair's (0) or the others' (1).
    let side = |mover: u8| u64::from(pair_of(mover) != pair_of(seat));
    if game.phase == Phase::Mus {
        let share = TIE_SHARES[position as usize];
        let worth = tables(eight).worth(held.as_slice(), share).floor().min(9.0) as u64;
        let asked = moves.iter().filter(|m| m.1 == Action::Mus).count() as u64;
        let rounds = mus_rounds.min(abstraction.mus_rounds()) as u64;
        return base | worth << 7 | asked << 11 | rounds << 14;
    }
    let lance = game.lance.expect("a lance is on");
    let odds = tables(eight).odds(lance, held.as_slice());
    // From version 2, grande and chica are told apart by finer bands: every hand
    // plays them.
    let bands = if abstraction != Abstraction::V1 && matches!(lance, Lance::Grande | Lance::Chica) {
        16.0
    } else {
        8.0
    };
    let strength = ((odds.win + odds.tie / 2.0) * bands)
        .floor()
        .min(bands - 1.0) as u64;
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
    if abstraction == Abstraction::V1 {
        // The lance's whole sequence: each move its kind, as version 1 numbered
        // them, and its pair's side.
        let mut sequence = 0u64;
        let mut length = 0u64;
        for &(mover, action, at) in moves {
            if at != Some(lance) {
                continue;
            }
            let Some(kind) = abstraction.of(action) else {
                continue;
            };
            let number = V1_STORED
                .iter()
                .position(|&k| k == kind)
                .expect("a v1 kind") as u64;
            if length < 7 {
                sequence |= (number * 2 + side(mover)) << (4 * length);
            }
            length += 1;
        }
        return 1
            | base
            | (lance as u64) << 7
            | strength << 10
            | pattern << 13
            | pot << 16
            | length.min(7) << 18
            | sequence << 21;
    }
    let mut earlier = 0u64;
    let mut cut = 0u64;
    // The lance's moves, as what they leave: up to two bets, each its kind and
    // its pair's side, and what the partner did in the lance.
    let mut bets = 0u64;
    let mut count = 0u64;
    let mut partner = 0u64;
    for &(mover, action, at) in moves {
        let Some(kind) = abstraction.of(action) else {
            continue;
        };
        if kind == Abstract::NoMus {
            cut = side(mover);
        }
        if at.is_some() && at != Some(lance) && kind.bets() {
            // Which pairs bet in earlier lances: bit 0 its own, bit 1 the others.
            earlier |= 1 << side(mover);
        }
        if at != Some(lance) {
            continue;
        }
        if kind.bets() && count < 2 {
            let size = match kind {
                Abstract::Bet => 1,
                Abstract::BigBet => 2,
                _ => 3,
            };
            bets |= (size * 2 + side(mover)) << (3 * count);
            count += 1;
        }
        if mover != seat && pair_of(mover) == pair_of(seat) {
            partner = match kind {
                Abstract::Paso => 1,
                Abstract::NoQuiero => 2,
                _ => 3,
            };
        }
    }
    let key = 1
        | base
        | (lance as u64) << 7
        | strength << 10
        | pattern << 14
        | cut << 17
        | count << 18
        | bets << 20
        | partner << 26;
    match abstraction {
        Abstraction::Full => key | pot << 28 | earlier << 30,
        _ => key,
    }
}

/// Regrets and the strategy summed over the hands, by abstract action. Kept in
/// single precision, which halves the table that training reads.
#[derive(Clone, Copy, Default)]
struct Node {
    regrets: [f32; KINDS],
    sums: [f32; KINDS],
}

/// The strategy of regret matching: in proportion to the positive regrets, or
/// even if none is positive.
fn matched(regrets: &[f32; KINDS], open: &[Abstract]) -> [f64; KINDS] {
    let mut strategy = [0.0; KINDS];
    let total: f64 = open
        .iter()
        .map(|&a| f64::from(regrets[a as usize].max(0.0)))
        .sum();
    for &a in open {
        strategy[a as usize] = if total > 0.0 {
            f64::from(regrets[a as usize].max(0.0)) / total
        } else {
            1.0 / open.len() as f64
        };
    }
    strategy
}

// The table is split by key into this many shards, so that the updates of a
// batch can be added to it by every thread at once.
const SHARDS: usize = 64;

fn shard_of(key: u64) -> usize {
    // A multiplicative hash spreads keys that differ only in their high bits.
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % SHARDS
}

/// Nodes by information set, in shards.
#[derive(Default)]
struct Table {
    shards: Vec<HashMap<u64, Node>>,
}

impl Table {
    fn new() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| HashMap::new()).collect(),
        }
    }

    fn get(&self, key: u64) -> Option<&Node> {
        self.shards[shard_of(key)].get(&key)
    }

    fn entry(&mut self, key: u64) -> &mut Node {
        self.shards[shard_of(key)].entry(key).or_default()
    }

    fn len(&self) -> usize {
        self.shards.iter().map(HashMap::len).sum()
    }

    fn iter(&self) -> impl Iterator<Item = (&u64, &Node)> {
        self.shards.iter().flatten()
    }
}

/// A strategy for the abstract game: by information set, the probability of each
/// abstract action. Information sets it has never met are played evenly.
#[derive(Clone)]
pub struct Policy {
    pub abstraction: Abstraction,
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

    /// Write the policy: what its version starts with, a count, then per
    /// information set its key and the probability of each abstract action the
    /// version has, in its order, rounded to 1/255.
    pub fn save(&self, out: &mut impl Write) -> std::io::Result<()> {
        let mut keys: Vec<&u64> = self.strategy.keys().collect();
        keys.sort_unstable();
        out.write_all(self.abstraction.magic())?;
        out.write_all(&(keys.len() as u64).to_le_bytes())?;
        for key in keys {
            out.write_all(&key.to_le_bytes())?;
            let p = self.strategy[key];
            let bytes: Vec<u8> = self
                .abstraction
                .stored()
                .iter()
                .map(|&a| (p[a as usize] * 255.0).round() as u8)
                .collect();
            out.write_all(&bytes)?;
        }
        Ok(())
    }

    pub fn load(input: &mut impl Read) -> std::io::Result<Self> {
        let invalid = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 12];
        input.read_exact(&mut magic)?;
        let abstraction = [Abstraction::V1, Abstraction::V2, Abstraction::Full]
            .into_iter()
            .find(|a| a.magic() == &magic)
            .ok_or_else(|| invalid("not a CFR policy"))?;
        let stored = abstraction.stored();
        let mut count = [0u8; 8];
        input.read_exact(&mut count)?;
        let mut strategy = HashMap::new();
        for _ in 0..u64::from_le_bytes(count) {
            let mut key = [0u8; 8];
            input.read_exact(&mut key)?;
            let mut bytes = vec![0u8; stored.len()];
            input.read_exact(&mut bytes)?;
            let mut p = [0.0f32; KINDS];
            for (&a, &b) in stored.iter().zip(&bytes) {
                p[a as usize] = f32::from(b) / 255.0;
            }
            strategy.insert(u64::from_le_bytes(key), p);
        }
        Ok(Self {
            abstraction,
            strategy,
        })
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
    pub abstraction: Abstraction,
    table: &'static WinTable,
}

impl Rules {
    pub fn new(eight: bool, target: u16, params: Params, abstraction: Abstraction) -> Self {
        Self {
            eight,
            target,
            params,
            abstraction,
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

/// The hand numbered `number` of a run seeded with `seed`: its own generator.
fn generator(seed: [u32; 2], number: u64) -> Mt {
    Mt::from_key(&[seed[0], seed[1], (number >> 32) as u32, number as u32])
}

fn seed_of(key: &[u32]) -> [u32; 2] {
    let mut rng = Mt::from_key(key);
    [rng.next_u32(), rng.next_u32()]
}

// Hands in a chunk, run by one thread, and chunks in a batch, which all play
// against the strategy as it stood when the batch began.
const CHUNK: u64 = 1_024;
const BATCH: u64 = 64;

/// One chunk's view of the training: the table as the batch found it, and the
/// chunk's own updates to it.
struct Learner<'a> {
    rules: &'a Rules,
    table: &'a Table,
    /// A policy held fixed, and the pair that plays it: for a best response.
    fixed: Option<(&'a Policy, u8)>,
    updates: Table,
}

impl Learner<'_> {
    fn strategy(&self, key: u64, open: &[Abstract]) -> [f64; KINDS] {
        let regrets = self.table.get(key).map_or([0.0; KINDS], |n| n.regrets);
        matched(&regrets, open)
    }

    /// The value of the hand to the traverser's pair, under the strategy. The
    /// pair `expert`, if any, plays as the expert instead, bluffs included.
    fn traverse(&mut self, mut hand: Hand, traverser: u8, expert: Option<u8>, rng: &mut Mt) -> f64 {
        let abstraction = self.rules.abstraction;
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
            let seat = hand.game.current_player().expect("someone is to act");
            if expert == Some(pair_of(seat)) {
                // The expert plays the real game, choices the abstraction lacks
                // included.
                let (action, bluff) = policy(&self.rules.params, &hand.game);
                let bluffs = bluff > 0.0 && rng.random() < bluff;
                hand.step(if bluffs { Action::Envido(2) } else { action });
                continue;
            }
            let open = choices(abstraction, &hand.game, &hand.moves, hand.mus_rounds);
            if open.len() == 1 {
                hand.step(open[0].action());
                continue;
            }
            let key = key(abstraction, &hand.game, &hand.moves, hand.mus_rounds);
            if let Some((policy, pair)) = self.fixed
                && pair_of(seat) == pair
            {
                let p = policy.play(key, &open);
                hand.step(sample(&p, &open, rng).action());
                continue;
            }
            let strategy = self.strategy(key, &open);
            if seat != traverser {
                // The others play the strategy, and it counts towards their average.
                let node = self.updates.entry(key);
                for &a in &open {
                    node.sums[a as usize] += strategy[a as usize] as f32;
                }
                hand.step(sample(&strategy, &open, rng).action());
                continue;
            }
            let mut values = [0.0; KINDS];
            let mut mean = 0.0;
            for &a in &open {
                let mut next = hand.clone();
                next.step(a.action());
                values[a as usize] = self.traverse(next, traverser, expert, rng);
                mean += strategy[a as usize] * values[a as usize];
            }
            let node = self.updates.entry(key);
            for &a in &open {
                node.regrets[a as usize] += (values[a as usize] - mean) as f32;
                if self.fixed.is_some() {
                    // A best response is read from the information sets it met.
                    node.sums[a as usize] += strategy[a as usize] as f32;
                }
            }
            return mean;
        }
    }
}

/// A shard of the table and the chunks' updates to it, in order.
type Merge<'a> = (&'a mut HashMap<u64, Node>, Vec<HashMap<u64, Node>>);

/// Play hands `start` to `start + count` of the run seeded with `seed`, and add
/// what they teach to `table`; `traverser` says which seat explores in each hand.
/// In a share `exploit` of the hands, drawn from each hand's own generator, the
/// traverser's opponents play as the expert: a restricted Nash response.
#[allow(clippy::too_many_arguments)]
fn learn(
    rules: &Rules,
    table: &mut Table,
    fixed: Option<(&Policy, u8)>,
    exploit: f64,
    seed: [u32; 2],
    start: u64,
    count: u64,
    threads: usize,
    traverser: &(dyn Fn(u64) -> u8 + Sync),
) {
    let mut done = 0;
    while done < count {
        let batch = (count - done).min(CHUNK * BATCH);
        let first = start + done;
        let chunks: Vec<(u64, u64)> = (0..batch.div_ceil(CHUNK))
            .map(|c| (first + c * CHUNK, CHUNK.min(batch - c * CHUNK)))
            .collect();
        let snapshot = &*table;
        let mut results: Vec<(usize, Table)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads.max(1))
                .map(|t| {
                    let chunks = &chunks;
                    scope.spawn(move || {
                        let mut out = Vec::new();
                        for (index, &(from, size)) in chunks.iter().enumerate() {
                            if index % threads.max(1) != t {
                                continue;
                            }
                            let mut learner = Learner {
                                rules,
                                table: snapshot,
                                fixed,
                                updates: Table::new(),
                            };
                            for number in from..from + size {
                                let mut rng = generator(seed, number);
                                let hand = rules.deal(&mut rng);
                                let explorer = traverser(number);
                                // Drawn only when it may be, so that a run without
                                // it deals the same hands as before.
                                let expert = (exploit > 0.0 && rng.random() < exploit)
                                    .then(|| 1 - pair_of(explorer));
                                learner.traverse(hand, explorer, expert, &mut rng);
                            }
                            out.push((index, learner.updates));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("a training thread finishes"))
                .collect()
        });
        results.sort_unstable_by_key(|(index, _)| *index);
        // Each shard takes the chunks' updates to it in the order of the chunks,
        // and the shards are shared out among the threads.
        let mut by_shard: Vec<Vec<HashMap<u64, Node>>> = (0..SHARDS).map(|_| Vec::new()).collect();
        for (_, updates) in results {
            for (shard, part) in updates.shards.into_iter().enumerate() {
                by_shard[shard].push(part);
            }
        }
        let threads = threads.max(1);
        let mut work: Vec<Vec<Merge>> = (0..threads).map(|_| Vec::new()).collect();
        for (i, pair) in table.shards.iter_mut().zip(by_shard).enumerate() {
            work[i % threads].push(pair);
        }
        std::thread::scope(|scope| {
            for jobs in work {
                scope.spawn(move || {
                    for (shard, parts) in jobs {
                        for part in parts {
                            for (key, update) in part {
                                let node = shard.entry(key).or_default();
                                for a in 0..KINDS {
                                    node.regrets[a] =
                                        (node.regrets[a] + update.regrets[a]).max(0.0);
                                    node.sums[a] += update.sums[a];
                                }
                            }
                        }
                    }
                });
            }
        });
        done += batch;
    }
}

/// External-sampling Monte Carlo CFR on the abstract game.
pub struct Trainer {
    pub rules: Rules,
    nodes: Table,
    pub iterations: u64,
    seed: [u32; 2],
    pub threads: usize,
    /// The share of hands in which the explorer's opponents play as the expert.
    pub exploit: f64,
}

impl Trainer {
    pub fn new(rules: Rules, seed_key: &[u32], threads: usize, exploit: f64) -> Self {
        Self {
            rules,
            nodes: Table::new(),
            iterations: 0,
            seed: seed_of(seed_key),
            threads,
            exploit,
        }
    }

    pub fn infosets(&self) -> usize {
        self.nodes.len()
    }

    /// Train for `iterations` more hands, the seats exploring in turn.
    pub fn train(&mut self, iterations: u64) {
        let traverser = |number: u64| (number % 4) as u8;
        learn(
            &self.rules,
            &mut self.nodes,
            None,
            self.exploit,
            self.seed,
            self.iterations,
            iterations,
            self.threads,
            &traverser,
        );
        self.iterations += iterations;
    }

    /// The average strategy so far.
    pub fn policy(&self) -> Policy {
        let strategy = self
            .nodes
            .iter()
            .filter_map(|(&key, node)| {
                let total: f32 = node.sums.iter().sum();
                (total > 0.0).then(|| (key, node.sums.map(|s| s / total)))
            })
            .collect();
        Policy {
            abstraction: self.rules.abstraction,
            strategy,
        }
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

/// The best response read from what CFR against a fixed policy learned: at each
/// information set, the action with the most regret. Against a policy held
/// fixed, the best action is pure.
fn response(nodes: &Table, abstraction: Abstraction) -> Policy {
    let strategy = nodes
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
    Policy {
        abstraction,
        strategy,
    }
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
    threads: usize,
) -> [f64; 2] {
    let seed = seed_of(seed_key);
    [0u8, 1].map(|pair| {
        let mut nodes = Table::new();
        let traverser = move |number: u64| pair + 2 * (number % 2) as u8;
        let trained = [seed[0], seed[1] ^ u32::from(pair) << 31];
        learn(
            rules,
            &mut nodes,
            Some((policy, 1 - pair)),
            0.0,
            trained,
            0,
            iterations,
            threads,
            &traverser,
        );
        let response = response(&nodes, rules.abstraction);
        let played = [seed[0] ^ 0x5555_5555, seed[1] ^ u32::from(pair) << 31];
        let total: f64 = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads.max(1))
                .map(|t| {
                    let (response, played) = (&response, played);
                    scope.spawn(move || {
                        let mut sum = 0.0;
                        for number in (t as u64..u64::from(hands)).step_by(threads.max(1)) {
                            let mut rng = generator(played, number);
                            sum += play_hand(
                                rules,
                                &mut rng,
                                |seat| {
                                    if pair_of(seat) == pair {
                                        response
                                    } else {
                                        policy
                                    }
                                },
                                pair,
                            );
                        }
                        sum
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a thread finishes"))
                .sum()
        });
        total / f64::from(hands)
    })
}

/// Play one hand with each seat's policy, and its value to `pair`.
fn play_hand<'p>(
    rules: &Rules,
    rng: &mut Mt,
    policy_of: impl Fn(u8) -> &'p Policy,
    pair: u8,
) -> f64 {
    let mut hand = rules.deal(rng);
    while !hand.over() {
        if hand.game.phase == Phase::Discard {
            rules.discard(&mut hand);
            continue;
        }
        let abstraction = rules.abstraction;
        let open = choices(abstraction, &hand.game, &hand.moves, hand.mus_rounds);
        let seat = hand.game.current_player().expect("someone is to act");
        let key = key(abstraction, &hand.game, &hand.moves, hand.mus_rounds);
        let p = policy_of(seat).play(key, &open);
        hand.step(sample(&p, &open, rng).action());
    }
    let value = rules.value(&hand);
    if pair == 0 { value } else { 1.0 - value }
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
    let abstraction = policy.abstraction;
    let open = choices(abstraction, game, moves, mus_rounds);
    if open.len() == 1 {
        return Some(open[0].action());
    }
    let key = key(abstraction, game, moves, mus_rounds);
    let p = policy.get(key, &open)?;
    Some(sample(&p, &open, rng).action())
}

/// The policy's chance of each choice open to the seat to act, given what it
/// sees: None where `decide` would give None.
pub fn strategy(
    policy: &Policy,
    game: &Game,
    moves: &[Move],
    mus_rounds: usize,
) -> Option<Vec<(Action, f64)>> {
    if game.phase == Phase::Discard {
        return None;
    }
    let abstraction = policy.abstraction;
    let open = choices(abstraction, game, moves, mus_rounds);
    if open.len() == 1 {
        return Some(vec![(open[0].action(), 1.0)]);
    }
    let key = key(abstraction, game, moves, mus_rounds);
    let p = policy.get(key, &open)?;
    Some(open.iter().map(|&a| (a.action(), p[a as usize])).collect())
}
