//! The blueprint: how a search takes the others to play, and everyone, itself
//! included, to play after the decision it is making. Either the expert, or a
//! CFR policy with the expert wherever the policy has nothing to say.
//!
//! The blueprint reads the others' moves when worlds are weighed, plays their
//! moves in the tree and every seat in the rollouts. A CFR policy needs the moves
//! of the current round for its information sets, so a game in a search is
//! stepped through `Players`, which keeps them.

use crate::cfr::{self, Policy};
use crate::expert::{Expert, Params, policy};
use crate::game::{Action, Game, IllegalAction, Phase};
use crate::mt::Mt;
use crate::world::Move;

#[derive(Clone, Copy)]
pub enum Blueprint<'a> {
    Expert(&'a Params),
    Cfr {
        policy: &'a Policy,
        fallback: &'a Params,
    },
}

impl<'a> Blueprint<'a> {
    fn expert(&self) -> &'a Params {
        match *self {
            Blueprint::Expert(params) => params,
            Blueprint::Cfr { fallback, .. } => fallback,
        }
    }

    /// How likely the player to act was to choose `action`, had it played as the
    /// blueprint, `moves` and `mus_rounds` being what the round showed before.
    /// Bets of any size count as one choice for the expert; for the policy, as
    /// the abstraction counts them. Nothing is less likely than `slip`.
    pub fn likelihood(
        &self,
        game: &Game,
        action: Action,
        moves: &[Move],
        mus_rounds: usize,
        slip: f64,
    ) -> f64 {
        if let Blueprint::Cfr { policy, .. } = *self
            && game.phase != Phase::Discard
        {
            let abstraction = policy.abstraction;
            let open = cfr::choices(abstraction, game, moves, mus_rounds);
            let key = cfr::key(abstraction, game, moves, mus_rounds);
            if let (Some(p), Some(kind)) = (policy.get(key, &open), abstraction.of(action)) {
                let p = if open.contains(&kind) {
                    p[kind as usize]
                } else {
                    0.0
                };
                return p.max(slip);
            }
        }
        let kind = |a: Action| match a {
            Action::Envido(_) => Action::Envido(0),
            other => other,
        };
        let (chosen, bluff) = policy(self.expert(), game);
        let p = if kind(action) == kind(chosen) {
            1.0 - bluff
        } else if bluff > 0.0 && kind(action) == Action::Envido(0) {
            bluff
        } else {
            0.0
        };
        p.max(slip)
    }
}

/// The blueprint in all four seats of one game, with the moves of the round.
#[derive(Clone)]
pub struct Players<'a> {
    blueprint: Blueprint<'a>,
    experts: [Expert; 4],
    rng: Mt,
    moves: Vec<Move>,
    mus_rounds: usize,
    hand: u32,
}

impl<'a> Players<'a> {
    /// Seeded from `key`; `moves` and `mus_rounds` are what the game's current
    /// round has shown so far.
    pub fn new(
        blueprint: Blueprint<'a>,
        key: [u32; 2],
        game: &Game,
        moves: &[Move],
        mus_rounds: usize,
    ) -> Self {
        let params = blueprint.expert();
        Self {
            blueprint,
            experts: [0, 1, 2, 3].map(|s| Expert::new(*params, &[key[0], key[1], s])),
            rng: Mt::from_key(&[key[0], key[1], 4]),
            moves: moves.to_vec(),
            mus_rounds,
            hand: game.hand_number,
        }
    }

    /// What the seat to act plays.
    pub fn act(&mut self, game: &Game) -> Action {
        let seat = game.current_player().expect("someone is to act");
        if let Blueprint::Cfr { policy, .. } = self.blueprint
            && let Some(action) =
                cfr::decide(policy, game, &self.moves, self.mus_rounds, &mut self.rng)
        {
            return action;
        }
        self.experts[seat as usize].act(game)
    }

    /// Apply the action of the seat to act, whoever chose it, and note it.
    pub fn step(&mut self, game: &mut Game, action: Action) -> Result<(), IllegalAction> {
        let seat = game.current_player().ok_or(IllegalAction)?;
        let lance = game.lance;
        let discarding = game.phase == Phase::Discard;
        game.step(action)?;
        if game.hand_number != self.hand {
            // A new hand: nothing of the last one is in its rounds.
            self.hand = game.hand_number;
            self.moves.clear();
            self.mus_rounds = 0;
        } else if discarding && game.phase == Phase::Mus {
            // Everyone has drawn, and the mus is asked again.
            self.moves.clear();
            self.mus_rounds += 1;
        } else {
            self.moves.push((seat, action, lance));
        }
        Ok(())
    }
}
