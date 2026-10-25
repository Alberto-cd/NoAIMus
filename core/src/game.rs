//! A game of mus, step for step as `noaimus.engine.game.Game` plays it: the same
//! seed deals the same cards, and the same actions lead to the same states.

use crate::cards::{Card, DECK, Hand, Stack, pile_order};
use crate::hands::{LANCES, Lance, lance_bonus, lance_key, lance_winner, pair_of, turn_order};
use crate::mt::Mt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Mus,
    NoMus,
    /// The cards thrown, as a mask over card indices.
    Discard(u64),
    Paso,
    /// Open a bet of this many stones, or raise the open bet by them.
    Envido(u8),
    Ordago,
    Quiero,
    NoQuiero,
}

impl Action {
    /// The action as an integer: the kind in the low four bits, in the order of
    /// the variants, and its argument above them, the stones of an envido or the
    /// card mask of a discard. This is how actions cross into Python.
    pub fn code(self) -> u64 {
        match self {
            Action::Mus => 0,
            Action::NoMus => 1,
            Action::Discard(mask) => 2 | mask << 4,
            Action::Paso => 3,
            Action::Envido(stones) => 4 | u64::from(stones) << 4,
            Action::Ordago => 5,
            Action::Quiero => 6,
            Action::NoQuiero => 7,
        }
    }

    pub fn from_code(code: u64) -> Option<Self> {
        let arg = code >> 4;
        Some(match code & 0xf {
            0 => Action::Mus,
            1 => Action::NoMus,
            2 => Action::Discard(arg),
            3 => Action::Paso,
            4 => Action::Envido(u8::try_from(arg).ok()?),
            5 => Action::Ordago,
            6 => Action::Quiero,
            7 => Action::NoQuiero,
            _ => return None,
        })
        .filter(|action| action.code() == code)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Mus = 0,
    Discard = 1,
    Betting = 2,
    Finished = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bet {
    pub bettor: u8,
    pub stake: u16,
    pub standing: u16,
    pub ordago: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Award {
    pub hand: u32,
    pub lance: Lance,
    pub pair: u8,
    pub stones: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub eight: bool,
    pub target: u16,
    pub starting_score: [u16; 2],
    pub starting_mano: Option<u8>,
}

#[derive(Debug)]
pub struct IllegalAction;

// The 15 ways of choosing cards from a hand of four, by position, in the order
// `itertools.combinations` gives them for sizes 1 to 4.
const DISCARDS: [&[usize]; 15] = [
    &[0],
    &[1],
    &[2],
    &[3],
    &[0, 1],
    &[0, 2],
    &[0, 3],
    &[1, 2],
    &[1, 3],
    &[2, 3],
    &[0, 1, 2],
    &[0, 1, 3],
    &[0, 2, 3],
    &[1, 2, 3],
    &[0, 1, 2, 3],
];

#[derive(Clone)]
pub struct Game {
    pub config: Config,
    rng: Mt,
    pub scores: [u16; 2],
    pub mano: u8,
    pub winner: Option<u8>,
    pub hand_number: u32,
    pub awards: Vec<Award>,
    pub hands: [Hand; 4],
    /// Top card last.
    pub stock: Stack<DECK>,
    pub pile: Stack<DECK>,
    /// Per mus round, the number of cards each seat discarded, if it has yet.
    pub discard_counts: Vec<[Option<u8>; 4]>,
    pub pares_declared: Option<[bool; 4]>,
    pub juego_declared: Option<[bool; 4]>,
    pub phase: Phase,
    pub lance: Option<Lance>,
    pub bet: Option<Bet>,
    /// Per lance, what its winner collects besides hand bonuses, once closed.
    pub pots: [Option<u16>; 5],
    queue: Stack<4>,
    players: Stack<4>,
}

impl Game {
    /// A game from `seed_key`, the seed as `Mt::from_key` takes it. `stock` fixes
    /// the deck for the first hand, top card first.
    pub fn new(config: Config, seed_key: &[u32], stock: Option<&[Card]>) -> Self {
        let mut rng = Mt::from_key(seed_key);
        let mano = config.starting_mano.unwrap_or_else(|| rng.below(4) as u8);
        let mut game = Self {
            config,
            rng,
            scores: config.starting_score,
            mano,
            winner: None,
            hand_number: 0,
            awards: Vec::new(),
            hands: [Hand::default(); 4],
            stock: Stack::default(),
            pile: Stack::default(),
            discard_counts: Vec::new(),
            pares_declared: None,
            juego_declared: None,
            phase: Phase::Mus,
            lance: None,
            bet: None,
            pots: [None; 5],
            queue: Stack::default(),
            players: Stack::default(),
        };
        game.start_hand(stock);
        game
    }

    pub fn current_player(&self) -> Option<u8> {
        self.queue.first()
    }

    pub fn legal_actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        match self.phase {
            Phase::Mus => actions.extend([Action::Mus, Action::NoMus]),
            Phase::Discard => {
                let hand = self.hands[self.queue.as_slice()[0] as usize];
                let held = hand.as_slice();
                for positions in DISCARDS
                    .iter()
                    .filter(|p| p.iter().all(|&i| i < held.len()))
                {
                    let mask = positions.iter().fold(0u64, |m, &i| m | 1 << held[i]);
                    actions.push(Action::Discard(mask));
                }
            }
            Phase::Betting => match self.bet {
                Some(bet) if bet.ordago => actions.extend([Action::Quiero, Action::NoQuiero]),
                bet => {
                    let staked = match bet {
                        None => {
                            actions.push(Action::Paso);
                            0
                        }
                        Some(bet) => {
                            actions.extend([Action::Quiero, Action::NoQuiero]);
                            bet.stake
                        }
                    };
                    let most = self.config.target.saturating_sub(staked);
                    actions.extend((2..=most).map(|n| Action::Envido(n as u8)));
                    actions.push(Action::Ordago);
                }
            },
            Phase::Finished => {}
        }
        actions
    }

    pub fn is_legal(&self, action: Action) -> bool {
        match (self.phase, action) {
            (Phase::Mus, Action::Mus | Action::NoMus) => true,
            (Phase::Discard, Action::Discard(mask)) => {
                let hand = self.hands[self.queue.as_slice()[0] as usize];
                let held = hand.as_slice().iter().fold(0u64, |m, &c| m | 1 << c);
                mask != 0 && mask & !held == 0
            }
            (Phase::Betting, _) => match (self.bet, action) {
                (Some(_), Action::Quiero | Action::NoQuiero) => true,
                (Some(bet), _) if bet.ordago => false,
                (None, Action::Paso) => true,
                (bet, Action::Envido(n)) => {
                    let staked = bet.map_or(0, |b| b.stake);
                    n >= 2 && u16::from(n) + staked <= self.config.target
                }
                (_, Action::Ordago) => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Apply the current player's action.
    pub fn step(&mut self, action: Action) -> Result<(), IllegalAction> {
        if !self.is_legal(action) {
            return Err(IllegalAction);
        }
        let seat = self.queue.as_slice()[0];
        match action {
            Action::Mus => {
                self.queue.remove_first();
                if self.queue.is_empty() {
                    self.phase = Phase::Discard;
                    self.queue = Stack::from_slice(&turn_order(self.mano));
                    self.discard_counts.push([None; 4]);
                }
            }
            Action::NoMus => self.start_lance(Lance::Grande),
            Action::Discard(mask) => self.discard(seat, mask),
            Action::Paso => {
                self.queue.remove_first();
                if self.queue.is_empty() {
                    let en_paso = matches!(self.lance, Some(Lance::Grande | Lance::Chica));
                    self.close_lance(u16::from(en_paso));
                }
            }
            Action::Envido(stones) => {
                let previous = self.bet.map_or(0, |b| b.stake);
                self.open_bet(Bet {
                    bettor: seat,
                    stake: previous + u16::from(stones),
                    standing: previous.max(1),
                    ordago: false,
                });
            }
            Action::Ordago => {
                let previous = self.bet.map_or(0, |b| b.stake);
                self.open_bet(Bet {
                    bettor: seat,
                    stake: previous,
                    standing: previous.max(1),
                    ordago: true,
                });
            }
            Action::Quiero => self.accept_bet(),
            Action::NoQuiero => {
                self.queue.remove_first();
                if self.queue.is_empty() {
                    self.reject_bet();
                }
            }
        }
        Ok(())
    }

    /// Replace the hands, the stock, top card first, and, if given, the discard
    /// pile, in the order the cards were thrown: one way the cards a player cannot
    /// see might lie. Every card must be in exactly one place, each hand must keep
    /// its size, and so must the stock if the pile is kept.
    pub fn set_cards(
        &mut self,
        hands: [Hand; 4],
        stock: &[Card],
        pile: Option<&[Card]>,
    ) -> Result<(), String> {
        let pile = pile.unwrap_or(self.pile.as_slice());
        let mut seen = 0u64;
        let places = hands
            .iter()
            .flat_map(|h| h.as_slice())
            .chain(stock)
            .chain(pile);
        for &card in places {
            if card as usize >= DECK || seen & 1 << card != 0 {
                return Err(format!("card {card} is missing, repeated or unknown"));
            }
            seen |= 1 << card;
        }
        if seen != (1 << DECK) - 1 {
            return Err("every one of the 40 cards must be somewhere".into());
        }
        for (new, old) in hands.iter().zip(&self.hands) {
            if new.len() != old.len() {
                return Err("each hand must keep its number of cards".into());
            }
        }
        self.pile = Stack::from_slice(pile);
        self.hands = hands;
        self.stock = Stack::from_slice(stock);
        self.stock.as_mut_slice().reverse();
        Ok(())
    }

    fn start_hand(&mut self, stock: Option<&[Card]>) {
        let mut deck: Stack<DECK> = match stock {
            Some(cards) => Stack::from_slice(cards),
            None => {
                let mut deck = Stack::from_slice(&(0..DECK as u8).collect::<Vec<_>>());
                self.rng.shuffle(deck.as_mut_slice());
                deck
            }
        };
        deck.as_mut_slice().reverse();
        self.stock = deck;
        self.pile.clear();
        for seat in turn_order(self.mano) {
            let mut hand = Hand::default();
            for _ in 0..4 {
                hand.push(self.draw());
            }
            self.hands[seat as usize] = hand;
        }
        self.discard_counts.clear();
        self.pares_declared = None;
        self.juego_declared = None;
        self.lance = None;
        self.bet = None;
        self.pots = [None; 5];
        self.phase = Phase::Mus;
        self.queue = Stack::from_slice(&turn_order(self.mano));
    }

    fn draw(&mut self) -> Card {
        if self.stock.is_empty() {
            self.stock = self.pile;
            self.pile.clear();
            self.rng.shuffle(self.stock.as_mut_slice());
        }
        self.stock.pop().expect("the pile refills the stock")
    }

    fn discard(&mut self, seat: u8, mask: u64) {
        self.hands[seat as usize].retain(|card| mask & 1 << card == 0);
        let mut thrown: Vec<Card> = (0..DECK as u8).filter(|&c| mask & 1 << c != 0).collect();
        thrown.sort_unstable_by_key(|&card| pile_order(card));
        for card in &thrown {
            self.pile.push(*card);
        }
        if let Some(counts) = self.discard_counts.last_mut() {
            counts[seat as usize] = Some(thrown.len() as u8);
        }
        self.queue.remove_first();
        if self.queue.is_empty() {
            for player in turn_order(self.mano) {
                while self.hands[player as usize].len() < 4 {
                    let card = self.draw();
                    self.hands[player as usize].push(card);
                }
            }
            self.phase = Phase::Mus;
            self.queue = Stack::from_slice(&turn_order(self.mano));
        }
    }

    fn start_lance(&mut self, lance: Lance) {
        self.phase = Phase::Betting;
        self.lance = Some(lance);
        self.bet = None;
        let eight = self.config.eight;
        let mut players = Stack::<4>::default();
        for seat in turn_order(self.mano) {
            if lance_key(lance, self.hands[seat as usize].as_slice(), eight).is_some() {
                players.push(seat);
            }
        }
        let declared = [0, 1, 2, 3].map(|seat| players.contains(seat));
        match lance {
            Lance::Pares => self.pares_declared = Some(declared),
            Lance::Juego => self.juego_declared = Some(declared),
            _ => {}
        }
        let first_pair = players.first().map(pair_of);
        if players.is_empty() {
            // No one has pares: the lance is skipped. No one has juego: punto.
            let next = if lance == Lance::Pares {
                Lance::Juego
            } else {
                Lance::Punto
            };
            self.start_lance(next);
        } else if players
            .as_slice()
            .iter()
            .all(|&s| Some(pair_of(s)) == first_pair)
        {
            self.close_lance(0);
        } else {
            self.players = players;
            self.queue = players;
        }
    }

    fn open_bet(&mut self, bet: Bet) {
        self.bet = Some(bet);
        let mut queue = Stack::default();
        for seat in turn_order(bet.bettor) {
            if self.players.contains(seat) && pair_of(seat) != pair_of(bet.bettor) {
                queue.push(seat);
            }
        }
        self.queue = queue;
    }

    fn accept_bet(&mut self) {
        let (bet, lance) = (
            self.bet.expect("a bet is open"),
            self.lance.expect("a lance is on"),
        );
        if bet.ordago {
            let pair = pair_of(self.winner_of(lance));
            self.award(pair, self.config.target - self.scores[pair as usize], lance);
        } else {
            self.close_lance(bet.stake);
        }
    }

    fn reject_bet(&mut self) {
        let (bet, lance) = (
            self.bet.expect("a bet is open"),
            self.lance.expect("a lance is on"),
        );
        self.award(pair_of(bet.bettor), bet.standing, lance);
        if self.winner.is_none() {
            self.close_lance(0);
        }
    }

    fn close_lance(&mut self, pot: u16) {
        let lance = self.lance.expect("a lance is on");
        self.bet = None;
        // Winning punto is always worth 1 stone, on top of any accepted bet.
        self.pots[lance as usize] = Some(pot + u16::from(lance == Lance::Punto));
        match lance {
            Lance::Grande => self.start_lance(Lance::Chica),
            Lance::Chica => self.start_lance(Lance::Pares),
            Lance::Pares => self.start_lance(Lance::Juego),
            Lance::Juego | Lance::Punto => self.score_hand(),
        }
    }

    fn score_hand(&mut self) {
        let eight = self.config.eight;
        for lance in LANCES {
            let Some(pot) = self.pots[lance as usize] else {
                continue;
            };
            let pair = pair_of(self.winner_of(lance));
            let bonuses: u16 = [pair, pair + 2]
                .iter()
                .map(|&seat| lance_bonus(lance, self.hands[seat as usize].as_slice(), eight))
                .sum();
            if pot + bonuses > 0 {
                self.award(pair, pot + bonuses, lance);
            }
            if self.winner.is_some() {
                return;
            }
        }
        self.mano = (self.mano + 1) % 4;
        self.hand_number += 1;
        self.start_hand(None);
    }

    fn winner_of(&self, lance: Lance) -> u8 {
        lance_winner(lance, &self.hands, self.mano, self.config.eight)
            .expect("someone takes part in a lance that was played")
    }

    fn award(&mut self, pair: u8, stones: u16, lance: Lance) {
        self.awards.push(Award {
            hand: self.hand_number,
            lance,
            pair,
            stones,
        });
        // Stones beyond the target are ignored.
        let score = &mut self.scores[pair as usize];
        *score = (*score + stones).min(self.config.target);
        if *score == self.config.target {
            self.winner = Some(pair);
            self.phase = Phase::Finished;
            self.bet = None;
            self.queue.clear();
        }
    }
}
