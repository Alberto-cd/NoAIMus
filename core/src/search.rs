//! Determinised Monte Carlo: deal the hidden cards at random many times, play
//! each candidate action out in every such world, and average.
//!
//! Every candidate is played in the same worlds, with the same seeds for the
//! rollouts, so the differences between them are not lost in the noise of the
//! deals. In every rollout all four seats play as the expert.

use std::time::{Duration, Instant};

use crate::expert::{Expert, Params};
use crate::game::{Action, Game};
use crate::hands::pair_of;
use crate::mt::Mt;
use crate::table::WinTable;
use crate::world::{Model, Position};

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

/// The four experts of a rollout, each seeded from `key` and its seat.
pub fn experts(params: &Params, key: [u32; 2]) -> [Expert; 4] {
    [0, 1, 2, 3].map(|s| Expert::new(*params, &[key[0], key[1], s]))
}

/// Let the experts play on until the objective is decided: the end of hand
/// `hand` for stones and chance, the end of the game for the game.
pub fn play_out(game: &mut Game, experts: &mut [Expert; 4], hand: u32, objective: Objective) {
    while let Some(player) = game.current_player() {
        let over = match objective {
            Objective::Stones | Objective::Chance(_) => game.hand_number != hand,
            Objective::Game => game.hand_number - hand >= MAX_HANDS,
        };
        if over {
            break;
        }
        let action = experts[player as usize].act(game);
        game.step(action).expect("the expert plays legal actions");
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

/// Play the game out from here with the expert in every seat; its value to the
/// pair of `seat`.
pub fn rollout(
    mut game: Game,
    seat: u8,
    objective: Objective,
    params: &Params,
    key: [u32; 2],
) -> f64 {
    let before = game.scores;
    let hand = game.hand_number;
    play_out(&mut game, &mut experts(params, key), hand, objective);
    score(&game, before, seat, objective)
}

// With a model, how many deals are weighed for every world played.
const PROPOSALS: usize = 10;

/// `count` worlds dealt from the position. With a model, they are drawn from
/// `PROPOSALS` times as many deals, each as likely to be drawn as its weight, so
/// that the deals that explain the others' moves best are the likeliest; this
/// costs the same however unlikely the moves were.
pub fn sample(
    position: &Position,
    layout: &crate::world::Layout,
    model: Option<&Model>,
    count: usize,
    rng: &mut Mt,
) -> Result<Vec<Game>, String> {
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
/// if they played as the expert in the rollouts, `slip` being the chance of a
/// move it would not make; see `sample`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate(
    position: &Position,
    candidates: &[Action],
    params: &Params,
    objective: Objective,
    worlds: usize,
    budget: Option<Duration>,
    slip: Option<f64>,
    rng: &mut Mt,
) -> Result<Vec<Vec<f64>>, String> {
    let model = slip.map(|slip| Model { params, slip });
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
                let mut game = world.clone();
                game.step(action)
                    .map_err(|_| format!("{action:?} is not legal here"))?;
                row.push(rollout(game, position.seat, objective, params, key));
            }
            values.push(row);
            played += 1;
        }
    }
    Ok(values)
}
