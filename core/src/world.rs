//! Worlds: ways the cards a player cannot see might lie, given what it has seen.
//!
//! A `Position` is what one seat knows when it is to act, taken from its
//! observation. A world is a game in the core that matches it in everything the
//! seat can see, the other hands, the stock and the discard pile dealt at random
//! from the cards the seat has not seen, and the pares and juego that the others
//! declared respected. The others' bets say nothing to it: every deal that fits the
//! declarations is as likely as any other.

use crate::cards::{Card, DECK, Hand, pile_order};
use crate::expert::{Params, policy};
use crate::game::{Action, Config, Game};
use crate::hands::{has_juego, pares, ranks, turn_order};
use crate::mt::Mt;

/// An action as the seat saw it: a discard shows only how many cards went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    Act(Action),
    Discarded(u8),
}

#[derive(Clone, Debug)]
pub struct Position {
    pub eight: bool,
    pub target: u16,
    pub scores: [u16; 2],
    pub mano: u8,
    pub seat: u8,
    pub hand: Vec<Card>,
    /// Every move of the current hand, in order.
    pub history: Vec<(u8, Seen)>,
    /// The cards the seat threw in each mus round of the hand, as masks.
    pub discards: Vec<u64>,
    pub pares_declared: Option<[bool; 4]>,
    pub juego_declared: Option<[bool; 4]>,
}

/// A card in the discard pile: one the seat threw, or one another seat threw.
#[derive(Clone, Copy, Debug)]
enum Slot {
    Known(u8, Card),
    Hidden(u8),
}

/// Where the cards are, as far as the seat can tell.
#[derive(Clone, Debug)]
pub struct Layout {
    sizes: [usize; 4],
    pile: Vec<Slot>,
    /// The moves of the mus round or the lances under way.
    round: usize,
    /// Where in the pile the cards thrown in the current round start.
    round_pile: usize,
    /// The cards the seat has not seen.
    unseen: Vec<Card>,
    /// The score when the current round began, before any rejected bet in it.
    start: [u16; 2],
}

/// The cards of one world, before they are put into a game.
struct Deal {
    hands: [Hand; 4],
    pile: Vec<Card>,
    stock: Vec<Card>,
}

const JOINT_TRIES: usize = 20_000;

impl Position {
    /// Follow the hand's cards from the deal: the size of each hand, what is in the
    /// pile and how many cards are left to draw.
    pub fn layout(&self) -> Result<Layout, String> {
        let mut sizes = [4usize; 4];
        let mut pile: Vec<Slot> = Vec::new();
        let mut stock = DECK - 16;
        let (mut own_rounds, mut thrown, mut round, mut round_pile) = (0, 0, 0, 0);
        for (i, &(seat, seen)) in self.history.iter().enumerate() {
            let Seen::Discarded(count) = seen else {
                continue;
            };
            let count = usize::from(count);
            if count == 0 || count > sizes[seat as usize] {
                return Err("a discard throws between one card and the whole hand".into());
            }
            sizes[seat as usize] -= count;
            if seat == self.seat {
                let mask = *self
                    .discards
                    .get(own_rounds)
                    .ok_or("a discard of the seat's own is missing")?;
                own_rounds += 1;
                let mut cards: Vec<Card> =
                    (0..DECK as u8).filter(|&c| mask & 1 << c != 0).collect();
                if cards.len() != count {
                    return Err("the seat's own discard does not match its count".into());
                }
                cards.sort_unstable_by_key(|&c| pile_order(c));
                pile.extend(cards.into_iter().map(|c| Slot::Known(seat, c)));
            } else {
                pile.extend((0..count).map(|_| Slot::Hidden(seat)));
            }
            thrown += 1;
            if thrown == 4 {
                for player in turn_order(self.mano) {
                    while sizes[player as usize] < 4 {
                        if stock == 0 {
                            // The pile is shuffled into a new stock; where the
                            // seat's own discards went, it cannot tell.
                            stock = pile.len();
                            pile.clear();
                        }
                        stock -= 1;
                        sizes[player as usize] += 1;
                    }
                }
                thrown = 0;
                round = i + 1;
                round_pile = pile.len();
            }
        }
        if sizes[self.seat as usize] != self.hand.len() {
            return Err("the seat's hand does not have the size its moves leave".into());
        }
        let mut seen = 0u64;
        for &card in &self.hand {
            seen |= 1 << card;
        }
        for slot in &pile {
            if let Slot::Known(_, card) = slot {
                seen |= 1 << card;
            }
        }
        let unseen: Vec<Card> = (0..DECK as u8).filter(|&c| seen & 1 << c == 0).collect();
        let hidden = pile.iter().filter(|s| matches!(s, Slot::Hidden(_))).count();
        let others: usize = (0..4)
            .filter(|&s| s != self.seat as usize)
            .map(|s| sizes[s])
            .sum();
        if unseen.len() != others + hidden + stock {
            return Err("the cards do not add up to the deck".into());
        }
        let mut layout = Layout {
            sizes,
            pile,
            round,
            round_pile,
            unseen,
            start: [0, 0],
        };
        // The stones of the bets rejected in the round are the same in every world.
        let mut rng = Mt::from_key(&[0]);
        let deal = self.deal(&layout, &mut rng);
        let (game, _) = self.replay(&layout, &deal, [0, 0], [0, 0], None, None)?;
        let scored = |pair: usize| self.scores[pair].checked_sub(game.scores[pair]);
        layout.start = [
            scored(0).ok_or("the score is less than the round has given")?,
            scored(1).ok_or("the score is less than the round has given")?,
        ];
        Ok(layout)
    }

    fn fits(&self, seat: usize, hand: &[Card]) -> bool {
        let held = ranks(hand, self.eight);
        let pares_ok = self
            .pares_declared
            .is_none_or(|d| d[seat] == pares(held.as_slice()).is_some());
        let juego_ok = self
            .juego_declared
            .is_none_or(|d| d[seat] == has_juego(held.as_slice()));
        pares_ok && juego_ok
    }

    fn others(&self) -> impl Iterator<Item = usize> + '_ {
        (0..4).filter(move |&s| s != self.seat as usize)
    }

    /// Deal the unseen cards at random until the other hands fit what was
    /// declared. If no joint deal fits after many tries, hands are dealt one seat
    /// at a time, each until it fits on its own, which is nearly as good.
    fn deal(&self, layout: &Layout, rng: &mut Mt) -> Deal {
        let mut pool = layout.unseen.clone();
        let constrained = self.pares_declared.is_some() || self.juego_declared.is_some();
        for _ in 0..JOINT_TRIES {
            rng.shuffle(&mut pool);
            let mut hands = [Hand::default(); 4];
            hands[self.seat as usize] = Hand::from_slice(&self.hand);
            let mut at = 0;
            for seat in self.others() {
                hands[seat] = Hand::from_slice(&pool[at..at + layout.sizes[seat]]);
                at += layout.sizes[seat];
            }
            let fits = !constrained
                || self
                    .others()
                    .all(|seat| self.fits(seat, hands[seat].as_slice()));
            if fits {
                return self.finish(layout, hands, &pool[at..]);
            }
        }
        // One seat at a time.
        rng.shuffle(&mut pool);
        let mut hands = [Hand::default(); 4];
        hands[self.seat as usize] = Hand::from_slice(&self.hand);
        let mut rest = pool;
        for seat in self.others() {
            let size = layout.sizes[seat];
            for _ in 0..JOINT_TRIES {
                rng.shuffle(&mut rest);
                if self.fits(seat, &rest[..size]) {
                    break;
                }
            }
            hands[seat] = Hand::from_slice(&rest[..size]);
            rest.drain(..size);
        }
        self.finish(layout, hands, &rest)
    }

    fn finish(&self, layout: &Layout, hands: [Hand; 4], rest: &[Card]) -> Deal {
        let mut rest = rest.iter().copied();
        let pile = layout
            .pile
            .iter()
            .map(|slot| match *slot {
                Slot::Known(_, card) => card,
                Slot::Hidden(_) => rest.next().expect("enough cards for the pile"),
            })
            .collect();
        Deal {
            hands,
            pile,
            stock: rest.collect(),
        }
    }

    /// One world: a game in the core, at the seat's turn, with the hidden cards
    /// dealt at random. Its own seed, drawn from `rng`, deals the hands after this
    /// one.
    ///
    /// With a model, the world comes with its weight: how likely the others were
    /// to make the moves of the current round, had they held the hands dealt to
    /// them and played as the model.
    pub fn world(
        &self,
        layout: &Layout,
        rng: &mut Mt,
        model: Option<&Model>,
    ) -> Result<(Game, f64), String> {
        let deal = self.deal(layout, rng);
        let key = [rng.next_u32(), rng.next_u32()];
        let (game, weight) = self.replay(layout, &deal, key, layout.start, model, None)?;
        if game.scores != self.scores {
            return Err("the score does not follow from the moves".into());
        }
        Ok((game, weight))
    }

    /// Deal each seat the hand it has now and what it threw in the current round,
    /// and play the round again on top.
    fn replay(
        &self,
        layout: &Layout,
        deal: &Deal,
        key: [u32; 2],
        start: [u16; 2],
        model: Option<&Model>,
        mut moves: Option<&mut Vec<Move>>,
    ) -> Result<(Game, f64), String> {
        let mut dealt: [Vec<Card>; 4] = deal.hands.map(|h| h.as_slice().to_vec());
        let mut thrown: [u64; 4] = [0; 4];
        let slots = &layout.pile[layout.round_pile..];
        for (slot, &card) in slots.iter().zip(&deal.pile[layout.round_pile..]) {
            let (Slot::Known(seat, _) | Slot::Hidden(seat)) = *slot;
            dealt[seat as usize].push(card);
            thrown[seat as usize] |= 1 << card;
        }
        let mut stock: Vec<Card> = Vec::with_capacity(DECK);
        for seat in turn_order(self.mano) {
            stock.extend(&dealt[seat as usize]);
        }
        let mut used = 0u64;
        for &card in &stock {
            used |= 1 << card;
        }
        stock.extend((0..DECK as u8).filter(|&c| used & 1 << c == 0));
        let config = Config {
            eight: self.eight,
            target: self.target,
            starting_score: start,
            starting_mano: Some(self.mano),
        };
        let mut game = Game::new(config, &key, Some(&stock));
        let mut weight = 1.0;
        for &(seat, seen) in &self.history[layout.round..] {
            let action = match seen {
                Seen::Act(action) => {
                    if let Some(model) = model
                        && seat != self.seat
                    {
                        weight *= model.likelihood(&game, action);
                    }
                    action
                }
                Seen::Discarded(_) => Action::Discard(thrown[seat as usize]),
            };
            if let Some(moves) = moves.as_deref_mut() {
                moves.push((seat, action, game.lance));
            }
            game.step(action)
                .map_err(|_| "the hand cannot be played again in this world")?;
        }
        game.set_cards(deal.hands, &deal.stock, Some(&deal.pile))?;
        if game.current_player() != Some(self.seat) {
            return Err("the world is not at the seat's turn".into());
        }
        Ok((game, weight))
    }
}

/// A move of the current round: the seat, its action, and the lance it was made
/// in, if any.
pub type Move = (u8, Action, Option<crate::hands::Lance>);

impl Position {
    /// What the seat can see of the game when it is to act, as one world shows
    /// it: the game, with hidden cards dealt at random, the moves of the current
    /// round with their lances, and how many mus rounds were played before it.
    pub fn table(&self) -> Result<(Game, Vec<Move>, usize), String> {
        let layout = self.layout()?;
        let mut rng = Mt::from_key(&[0]);
        let deal = self.deal(&layout, &mut rng);
        let mut moves = Vec::new();
        let (mut game, _) =
            self.replay(&layout, &deal, [0, 0], layout.start, None, Some(&mut moves))?;
        game.scores = self.scores;
        let thrown = self
            .history
            .iter()
            .filter(|(_, seen)| matches!(seen, Seen::Discarded(_)))
            .count();
        Ok((game, moves, thrown / 4))
    }
}

/// How the others are taken to play, to judge how likely a world made them act as
/// they did.
pub struct Model<'a> {
    pub params: &'a Params,
    /// How likely a player is to do anything the model would not.
    pub slip: f64,
}

impl Model<'_> {
    /// How likely the player to act was to choose the action, as the model plays.
    /// Bets of any size count as the same choice.
    fn likelihood(&self, game: &Game, action: Action) -> f64 {
        let kind = |a: Action| match a {
            Action::Envido(_) => Action::Envido(0),
            other => other,
        };
        let (chosen, bluff) = policy(self.params, game);
        let p = if kind(action) == kind(chosen) {
            1.0 - bluff
        } else if bluff > 0.0 && kind(action) == Action::Envido(0) {
            bluff
        } else {
            0.0
        };
        p.max(self.slip)
    }
}
