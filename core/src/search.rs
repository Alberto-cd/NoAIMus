//! Determinised Monte Carlo: deal the hidden cards at random many times, play
//! each candidate action out in every such world, and average.
//!
//! Every candidate is played in the same worlds, with the same seeds for the
//! rollouts, so the differences between them are not lost in the noise of the
//! deals. In every rollout all four seats play as the blueprint: the expert, or
//! a CFR policy.

use std::time::{Duration, Instant};

use crate::blueprint::{Blueprint, Players};
use crate::game::{Action, Game};
use crate::hands::pair_of;
use crate::mt::Mt;
use crate::table::WinTable;
use crate::world::{Layout, Model, Position, World};

/// What a rollout is scored by, from the seat's pair's point of view.
#[derive(Clone, Copy)]
pub enum Objective {
    /// Stones won less stones lost, until the end of the hand.
    Stones,
    /// Whether the game is won: 1 if it is, 0 if it is lost, played to the end.
    Game,
    /// The chance of winning the game, played to the end of the hand and read
    /// from the table from there.
    Chance(&'static WinTable),
}

// A game rollout that has not ended after this many hands counts as a draw.
const MAX_HANDS: u32 = 200;

/// Let the blueprint play on until the objective is decided: the end of hand
/// `hand` for stones and chance, the end of the game for the game.
pub fn play_out(game: &mut Game, players: &mut Players, hand: u32, objective: Objective) {
    while game.current_player().is_some() {
        let over = match objective {
            Objective::Stones | Objective::Chance(_) => game.hand_number != hand,
            Objective::Game => game.hand_number - hand >= MAX_HANDS,
        };
        if over {
            break;
        }
        let action = players.act(game);
        players
            .step(game, action)
            .expect("the blueprint plays legal actions");
    }
}

/// What the game, played out, is worth to the pair of `seat`, from the score
/// `before`.
pub fn score(game: &Game, before: [u16; 2], seat: u8, objective: Objective) -> f64 {
    let (ours, theirs) = (pair_of(seat) as usize, 1 - pair_of(seat) as usize);
    match objective {
        Objective::Stones => {
            let gained = |pair: usize| f64::from(game.scores[pair]) - f64::from(before[pair]);
            gained(ours) - gained(theirs)
        }
        Objective::Game => match game.winner {
            Some(pair) if pair as usize == ours => 1.0,
            Some(_) => 0.0,
            None => 0.5,
        },
        Objective::Chance(table) => match game.winner {
            Some(pair) if pair as usize == ours => 1.0,
            Some(_) => 0.0,
            None => table.chance(
                game.scores[ours],
                game.scores[theirs],
                pair_of(game.mano) as usize == ours,
            ),
        },
    }
}

// With a model, how many deals are weighed for every world played.
const PROPOSALS: usize = 10;

/// `count` worlds dealt from the position. With a model, they are drawn from
/// `PROPOSALS` times as many deals, each as likely to be drawn as its weight, so
/// that the deals that explain the others' moves best are the likeliest; this
/// costs the same however unlikely the moves were.
pub fn sample(
    position: &Position,
    layout: &Layout,
    model: Option<&Model>,
    count: usize,
    rng: &mut Mt,
) -> Result<Vec<World>, String> {
    let Some(model) = model else {
        return (0..count)
            .map(|_| Ok(position.world(layout, rng, None)?.0))
            .collect();
    };
    let mut proposals = Vec::with_capacity(count * PROPOSALS);
    let mut total = 0.0;
    for _ in 0..count * PROPOSALS {
        let (world, weight) = position.world(layout, rng, Some(model))?;
        total += weight;
        proposals.push((world, total));
    }
    // Systematic resampling: `count` evenly spaced points on the cumulative weight.
    let offset = rng.random();
    let mut chosen = Vec::with_capacity(count);
    let mut at = 0;
    for i in 0..count {
        let point = (i as f64 + offset) / count as f64 * total;
        while at + 1 < proposals.len() && proposals[at].1 <= point {
            at += 1;
        }
        chosen.push(proposals[at].0.clone());
    }
    Ok(chosen)
}

/// The value of each candidate in each world played, world by world. It plays
/// `worlds` worlds, or fewer if `budget` runs out first, but always one.
/// Without a `slip`, every deal that fits the declarations is as likely as any
/// other; with one, deals are weighed by how well they explain the others' moves
/// if they played as the blueprint, `slip` being the chance of a move it would
/// not make; see `sample`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate(
    position: &Position,
    candidates: &[Action],
    blueprint: Blueprint,
    objective: Objective,
    worlds: usize,
    budget: Option<Duration>,
    slip: Option<f64>,
    rng: &mut Mt,
) -> Result<Vec<Vec<f64>>, String> {
    let model = slip.map(|slip| Model { blueprint, slip });
    let layout = position.layout()?;
    let start = Instant::now();
    let mut values = Vec::new();
    let mut played = 0;
    // Worlds are drawn in batches, so that a time budget can stop the search.
    let batch = if budget.is_some() { 8 } else { worlds.max(1) };
    'search: while played < worlds.max(1) {
        let count = batch.min(worlds.max(1) - played);
        for world in sample(position, &layout, model.as_ref(), count, rng)? {
            if played > 0 && budget.is_some_and(|b| start.elapsed() >= b) {
                break 'search;
            }
            let key = [rng.next_u32(), rng.next_u32()];
            let mut row = Vec::with_capacity(candidates.len());
            for &action in candidates {
                let mut game = world.game.clone();
                let mut players =
                    Players::new(blueprint, key, &game, &world.moves, world.mus_rounds);
                let (before, hand) = (game.scores, game.hand_number);
                players
                    .step(&mut game, action)
                    .map_err(|_| format!("{action:?} is not legal here"))?;
                play_out(&mut game, &mut players, hand, objective);
                row.push(score(&game, before, position.seat, objective));
            }
            values.push(row);
            played += 1;
        }
    }
    Ok(values)
}
