//! The chance of winning the game from each score, when every seat plays as the
//! expert: what a hand's result is worth for the game, without playing the rest
//! of the game out.
//!
//! The table is built backwards from the target. Every hand scores at least one
//! stone, since grande is always worth one to someone, so a hand from a score
//! only leads to scores already in the table. From each score, and with the mano
//! in either pair, the experts play `HANDS` hands; the chance there is the mean of
//! what each hand led to: the game won or lost in it, or the chance at the score
//! it left, with the mano in the other pair.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::blueprint::{Blueprint, Players};
use crate::expert::Params;
use crate::game::{Config, Game};
use crate::search::{Objective, play_out};

const HANDS: u32 = 128;

pub struct WinTable {
    target: u16,
    /// By our score, their score, and whether the next mano is ours (0) or theirs.
    chance: Vec<f64>,
}

impl WinTable {
    fn index(&self, ours: u16, theirs: u16, mano_ours: bool) -> usize {
        let t = usize::from(self.target);
        (usize::from(ours) * t + usize::from(theirs)) * 2 + usize::from(!mano_ours)
    }

    /// The chance that the pair with `ours` stones wins the game against the pair
    /// with `theirs`, the next hand's mano being in the first pair or not.
    pub fn chance(&self, ours: u16, theirs: u16, mano_ours: bool) -> f64 {
        if ours >= self.target {
            return 1.0;
        }
        if theirs >= self.target {
            return 0.0;
        }
        self.chance[self.index(ours, theirs, mano_ours)]
    }

    fn build(eight: bool, target: u16, params: &Params) -> Self {
        let t = usize::from(target);
        let mut table = Self {
            target,
            chance: vec![0.0; t * t * 2],
        };
        // Scores by their total, highest first; those of one total depend only on
        // higher totals, so they are computed together, in parallel.
        for total in (0..=2 * (target - 1)).rev() {
            let states: Vec<(u16, u16, bool)> = (0..target)
                .filter_map(|ours| total.checked_sub(ours).map(|theirs| (ours, theirs)))
                .filter(|&(_, theirs)| theirs < target)
                .flat_map(|(ours, theirs)| [(ours, theirs, true), (ours, theirs, false)])
                .collect();
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let chunk = states.len().div_ceil(threads).max(1);
            let computed: Vec<(usize, f64)> = std::thread::scope(|scope| {
                let table = &table;
                let handles: Vec<_> = states
                    .chunks(chunk)
                    .map(|part| {
                        scope.spawn(move || {
                            part.iter()
                                .map(|&(o, th, m)| {
                                    (
                                        table.index(o, th, m),
                                        table.estimate(eight, params, o, th, m),
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("a table thread finishes"))
                    .collect()
            });
            for (index, chance) in computed {
                table.chance[index] = chance;
            }
        }
        table
    }

    /// The mean, over hands played from the score, of what each led to.
    fn estimate(
        &self,
        eight: bool,
        params: &Params,
        ours: u16,
        theirs: u16,
        mano_ours: bool,
    ) -> f64 {
        let config = Config {
            eight,
            target: self.target,
            // Our pair sits in seats 0 and 2.
            starting_score: [ours, theirs],
            starting_mano: None,
        };
        let mut sum = 0.0;
        for k in 0..HANDS {
            // The mano alternates between the two seats of its pair.
            let mano = u8::from(!mano_ours) + 2 * (k % 2) as u8;
            let key = [u32::from(ours), u32::from(theirs), u32::from(mano), k];
            let config = Config {
                starting_mano: Some(mano),
                ..config
            };
            let mut game = Game::new(config, &key, None);
            let seeds = [k, u32::from(ours) << 8 | u32::from(theirs)];
            let mut players = Players::new(Blueprint::Expert(params), seeds, &game, &[], 0);
            play_out(&mut game, &mut players, 0, Objective::Stones);
            sum += match game.winner {
                Some(0) => 1.0,
                Some(_) => 0.0,
                // The next mano is the seat after this hand's, in the other pair.
                None => self.chance(game.scores[0], game.scores[1], !mano_ours),
            };
        }
        sum / f64::from(HANDS)
    }
}

/// The table for these rules and parameters, built the first time it is asked
/// for and kept for the life of the process.
pub fn win_table(eight: bool, target: u16, params: &Params) -> &'static WinTable {
    type Key = (bool, u16, [u64; crate::expert::PARAMETERS]);
    static TABLES: OnceLock<Mutex<HashMap<Key, &'static WinTable>>> = OnceLock::new();
    let key: Key = (eight, target, params.values().map(f64::to_bits));
    let tables = TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&table) = tables.lock().expect("the table cache").get(&key) {
        return table;
    }
    let table: &'static WinTable = Box::leak(Box::new(WinTable::build(eight, target, params)));
    let mut cached = tables.lock().expect("the table cache");
    cached.entry(key).or_insert(table)
}
