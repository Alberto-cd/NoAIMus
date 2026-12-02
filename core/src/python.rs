//! The Python module `noaimus._core`. `noaimus.core` wraps it in the interface of
//! the Python engine.
//!
//! Actions cross as integer codes: the kind in the low four bits, in the order of
//! `Action`'s variants, and its argument above them, the stones of an envido or the
//! card mask of a discard. Cards are indices into `full_deck()`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::blueprint::Blueprint;
use crate::cards::Hand;
use crate::expert::{Expert, PARAMETERS, Params};
use crate::game::{Action, Config, Game};
use crate::hands::LANCES;
use crate::mt::Mt;
use crate::search::{Objective, evaluate, sample};
use crate::table::win_table;
use crate::world::{Model, Position, Seen};

fn encode(action: Action) -> u64 {
    action.code()
}

fn decode(code: u64) -> Option<Action> {
    Action::from_code(code)
}

#[pyclass(module = "noaimus._core", from_py_object)]
#[derive(Clone)]
struct RawGame {
    game: Game,
}

#[pymethods]
impl RawGame {
    #[new]
    #[pyo3(signature = (eight, target, starting_score, starting_mano, seed_key, stock=None))]
    fn new(
        eight: bool,
        target: u16,
        starting_score: (u16, u16),
        starting_mano: Option<u8>,
        seed_key: Vec<u32>,
        stock: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        if seed_key.is_empty() {
            return Err(PyValueError::new_err(
                "the seed key needs at least one word",
            ));
        }
        let config = Config {
            eight,
            target,
            starting_score: [starting_score.0, starting_score.1],
            starting_mano,
        };
        Ok(Self {
            game: Game::new(config, &seed_key, stock.as_deref()),
        })
    }

    /// An independent copy of the game, random state included.
    fn copy(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn current_player(&self) -> Option<u8> {
        self.game.current_player()
    }

    fn legal_actions(&self) -> Vec<u64> {
        self.game.legal_actions().into_iter().map(encode).collect()
    }

    fn step(&mut self, code: u64) -> PyResult<()> {
        let action = decode(code).ok_or_else(|| PyValueError::new_err("unknown action code"))?;
        self.game
            .step(action)
            .map_err(|_| PyValueError::new_err("the action is not legal in this state"))
    }

    /// Deal the hidden cards differently: new hands, by seat, a new stock, top card
    /// first, and, if given, a new discard pile, in the order thrown.
    #[pyo3(signature = (hands, stock, pile=None))]
    fn set_cards(
        &mut self,
        hands: [Vec<u8>; 4],
        stock: Vec<u8>,
        pile: Option<Vec<u8>>,
    ) -> PyResult<()> {
        if hands.iter().any(|cards| cards.len() > 4) {
            return Err(PyValueError::new_err("a hand holds at most four cards"));
        }
        let hands = hands.map(|cards| Hand::from_slice(&cards));
        self.game
            .set_cards(hands, &stock, pile.as_deref())
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn phase(&self) -> u8 {
        self.game.phase as u8
    }

    #[getter]
    fn lance(&self) -> Option<u8> {
        self.game.lance.map(|lance| lance as u8)
    }

    /// The open bet as (bettor, stake, standing, ordago).
    #[getter]
    fn bet(&self) -> Option<(u8, u16, u16, bool)> {
        self.game
            .bet
            .map(|b| (b.bettor, b.stake, b.standing, b.ordago))
    }

    /// The closed lances, in order, with their pots.
    #[getter]
    fn pots(&self) -> Vec<(u8, u16)> {
        LANCES
            .iter()
            .filter_map(|&lance| self.game.pots[lance as usize].map(|pot| (lance as u8, pot)))
            .collect()
    }

    #[getter]
    fn scores(&self) -> (u16, u16) {
        (self.game.scores[0], self.game.scores[1])
    }

    #[getter]
    fn mano(&self) -> u8 {
        self.game.mano
    }

    #[getter]
    fn winner(&self) -> Option<u8> {
        self.game.winner
    }

    #[getter]
    fn hand_number(&self) -> u32 {
        self.game.hand_number
    }

    #[getter]
    fn hands(&self) -> Vec<Vec<u8>> {
        self.game
            .hands
            .iter()
            .map(|hand| hand.as_slice().to_vec())
            .collect()
    }

    #[getter]
    fn award_count(&self) -> usize {
        self.game.awards.len()
    }

    /// The awards from the `start`th on, as (hand, lance, pair, stones).
    #[pyo3(signature = (start=0))]
    fn awards(&self, start: usize) -> Vec<(u32, u8, u8, u16)> {
        let awards = self.game.awards.get(start..).unwrap_or_default();
        awards
            .iter()
            .map(|a| (a.hand, a.lance as u8, a.pair, a.stones))
            .collect()
    }

    /// Per mus round, (seat, cards discarded) in the order the seats discarded.
    #[getter]
    fn discard_counts(&self) -> Vec<Vec<(u8, u8)>> {
        let order = crate::hands::turn_order(self.game.mano);
        self.game
            .discard_counts
            .iter()
            .map(|counts| {
                order
                    .iter()
                    .filter_map(|&seat| counts[seat as usize].map(|n| (seat, n)))
                    .collect()
            })
            .collect()
    }

    #[getter]
    fn pares_declared(&self) -> Option<[bool; 4]> {
        self.game.pares_declared
    }

    #[getter]
    fn juego_declared(&self) -> Option<[bool; 4]> {
        self.game.juego_declared
    }

    /// The cards still to be drawn, top card first.
    #[getter]
    fn stock(&self) -> Vec<u8> {
        self.game.stock.as_slice().iter().rev().copied().collect()
    }

    /// The discarded cards, in the order they were thrown.
    #[getter]
    fn pile(&self) -> Vec<u8> {
        self.game.pile.as_slice().to_vec()
    }
}

/// The expert heuristic, run by the core: `ExpertAgent` with the same parameters,
/// in the order of `ExpertParameters`, and the same seed.
#[pyclass(module = "noaimus._core")]
struct RawExpert {
    expert: Expert,
}

#[pymethods]
impl RawExpert {
    #[new]
    fn new(parameters: [f64; PARAMETERS], seed_key: Vec<u32>) -> Self {
        Self {
            expert: Expert::new(Params::from_values(&parameters), &seed_key),
        }
    }

    /// The action of the seat whose turn it is, as a code.
    fn act(&mut self, game: &RawGame) -> PyResult<u64> {
        if game.game.current_player().is_none() {
            return Err(PyValueError::new_err("the game is over"));
        }
        Ok(encode(self.expert.act(&game.game)))
    }
}

/// What one seat knows when it is to act. A move in `history` is (seat, code),
/// with a discard as the code 8 + 16 times the number of cards thrown, since that
/// is all the seat saw of it; the seat's own discards are in `discards`.
#[pyclass(module = "noaimus._core", frozen)]
struct RawPosition {
    position: Position,
}

#[pymethods]
impl RawPosition {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        eight: bool,
        target: u16,
        scores: (u16, u16),
        mano: u8,
        seat: u8,
        hand: Vec<u8>,
        history: Vec<(u8, u64)>,
        discards: Vec<u64>,
        pares_declared: Option<[bool; 4]>,
        juego_declared: Option<[bool; 4]>,
    ) -> PyResult<Self> {
        let history = history
            .into_iter()
            .map(|(seat, code)| {
                let seen = if code & 0xf == 8 {
                    Seen::Discarded((code >> 4) as u8)
                } else {
                    Seen::Act(
                        decode(code).ok_or_else(|| PyValueError::new_err("unknown action code"))?,
                    )
                };
                Ok((seat, seen))
            })
            .collect::<PyResult<_>>()?;
        let position = Position {
            eight,
            target,
            scores: [scores.0, scores.1],
            mano,
            seat,
            hand,
            history,
            discards,
            pares_declared,
            juego_declared,
        };
        position.layout().map_err(PyValueError::new_err)?;
        Ok(Self { position })
    }

    /// One world that fits the position, dealt from the seed.
    fn world(&self, seed_key: Vec<u32>) -> PyResult<RawGame> {
        let layout = self.position.layout().map_err(PyValueError::new_err)?;
        let mut rng = Mt::from_key(&seed_key);
        let (game, _) = self
            .position
            .world(&layout, &mut rng, None)
            .map_err(PyValueError::new_err)?;
        Ok(RawGame { game: game.game })
    }
}

/// Determinised Monte Carlo from the position: for each world played, the value
/// of each candidate action code in it. The
/// rollouts are played by the expert with `parameters`; `objective` is "stones" or
/// "game"; `seconds`, if given, stops the search early. With `slip`, the deals are
/// weighed by how well they explain the others' moves, as `evaluate` describes.
#[pyfunction]
#[pyo3(signature = (position, candidates, parameters, objective, worlds, seconds, seed_key, slip=None, blueprint=None))]
#[allow(clippy::too_many_arguments)]
fn search(
    py: Python<'_>,
    position: &RawPosition,
    candidates: Vec<u64>,
    parameters: [f64; PARAMETERS],
    objective: &str,
    worlds: usize,
    seconds: Option<f64>,
    seed_key: Vec<u32>,
    slip: Option<f64>,
    blueprint: Option<PyRef<'_, RawPolicy>>,
) -> PyResult<Vec<Vec<f64>>> {
    if slip.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
        return Err(PyValueError::new_err("the slip is a probability"));
    }
    let params = Params::from_values(&parameters);
    let objective = objective_named(py, objective, &position.position, &params)?;
    let actions = candidates
        .iter()
        .map(|&code| decode(code).ok_or_else(|| PyValueError::new_err("unknown action code")))
        .collect::<PyResult<Vec<_>>>()?;
    let budget = seconds.map(std::time::Duration::from_secs_f64);
    let position = &position.position;
    let policy = blueprint.as_ref().map(|b| &b.policy);
    py.detach(|| {
        let mut rng = Mt::from_key(&seed_key);
        let blueprint = match policy {
            Some(policy) => Blueprint::Cfr {
                policy,
                fallback: &params,
            },
            None => Blueprint::Expert(&params),
        };
        evaluate(
            position, &actions, blueprint, objective, worlds, budget, slip, &mut rng,
        )
    })
    .map_err(PyValueError::new_err)
}

/// `count` worlds dealt from the position as the searches deal them, each as the
/// four hands by seat, as card indices: the seat's own, and the others' dealt at
/// random from the cards it has not seen. With `slip`, the deals are weighed by
/// how well they explain the others' moves, as `search::sample` describes.
#[pyfunction]
#[pyo3(signature = (position, parameters, count, seed_key, slip=None, blueprint=None))]
fn deal_worlds(
    py: Python<'_>,
    position: &RawPosition,
    parameters: [f64; PARAMETERS],
    count: usize,
    seed_key: Vec<u32>,
    slip: Option<f64>,
    blueprint: Option<PyRef<'_, RawPolicy>>,
) -> PyResult<Vec<Vec<Vec<u8>>>> {
    if slip.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
        return Err(PyValueError::new_err("the slip is a probability"));
    }
    let params = Params::from_values(&parameters);
    let policy = blueprint.as_ref().map(|b| &b.policy);
    let position = &position.position;
    py.detach(|| -> Result<Vec<Vec<Vec<u8>>>, String> {
        let blueprint = match policy {
            Some(policy) => Blueprint::Cfr {
                policy,
                fallback: &params,
            },
            None => Blueprint::Expert(&params),
        };
        let model = slip.map(|slip| Model { blueprint, slip });
        let layout = position.layout()?;
        let mut rng = Mt::from_key(&seed_key);
        let worlds = sample(position, &layout, model.as_ref(), count, &mut rng)?;
        Ok(worlds
            .iter()
            .map(|world| {
                world
                    .game
                    .hands
                    .iter()
                    .map(|hand| hand.as_slice().to_vec())
                    .collect()
            })
            .collect())
    })
    .map_err(PyValueError::new_err)
}

/// Each action tried at the root, as (code, visits, mean, variance); the
/// iterations run; and those dropped.
type SearchedRoot = (Vec<(u64, u32, f64, f64)>, usize, usize);

/// Information-set MCTS from the position, as `ismcts::search` describes. Returns,
/// for each action tried at the root, its code, its visits and the mean and
/// variance of its values,
/// the number of iterations run, and the number dropped because a node's action
/// could not be played in the world dealt.
#[pyfunction]
#[pyo3(signature = (position, parameters, objective, iterations, seconds, seed_key, slip=None, bets=vec![2, 5], exploration=0.7, blueprint=None))]
#[allow(clippy::too_many_arguments)]
fn ismcts(
    py: Python<'_>,
    position: &RawPosition,
    parameters: [f64; PARAMETERS],
    objective: &str,
    iterations: usize,
    seconds: Option<f64>,
    seed_key: Vec<u32>,
    slip: Option<f64>,
    bets: Vec<u8>,
    exploration: f64,
    blueprint: Option<PyRef<'_, RawPolicy>>,
) -> PyResult<SearchedRoot> {
    if slip.is_some_and(|s| !(0.0..=1.0).contains(&s)) {
        return Err(PyValueError::new_err("the slip is a probability"));
    }
    let params = Params::from_values(&parameters);
    let objective = objective_named(py, objective, &position.position, &params)?;
    let policy = blueprint.as_ref().map(|b| &b.policy);
    let settings = crate::ismcts::Settings {
        blueprint: match policy {
            Some(policy) => Blueprint::Cfr {
                policy,
                fallback: &params,
            },
            None => Blueprint::Expert(&params),
        },
        objective,
        exploration,
        iterations,
        budget: seconds.map(std::time::Duration::from_secs_f64),
        slip,
        bets,
    };
    let position = &position.position;
    let root = py
        .detach(|| {
            let mut rng = Mt::from_key(&seed_key);
            crate::ismcts::search(position, &settings, &mut rng)
        })
        .map_err(PyValueError::new_err)?;
    let actions = root
        .actions
        .into_iter()
        .map(|(action, visits, mean, variance)| (action.code(), visits, mean, variance))
        .collect();
    Ok((actions, root.iterations, root.lost))
}

/// The objective by name. The table that "chance" reads is built the first time
/// it is asked for, for the rules of the position and the rollouts' parameters.
fn objective_named(
    py: Python<'_>,
    name: &str,
    position: &Position,
    params: &Params,
) -> PyResult<Objective> {
    match name {
        "stones" => Ok(Objective::Stones),
        "game" => Ok(Objective::Game),
        "chance" => {
            let (eight, target) = (position.eight, position.target);
            Ok(Objective::Chance(
                py.detach(|| win_table(eight, target, params)),
            ))
        }
        _ => Err(PyValueError::new_err(
            "the objective is stones, game or chance",
        )),
    }
}

/// The chance of winning the game from a score, as the "chance" objective reads
/// it: the pair with `ours` stones against the one with `theirs`, the next mano in
/// the first pair or not, every seat playing as the expert with `parameters`.
#[pyfunction]
fn win_chance(
    py: Python<'_>,
    eight: bool,
    target: u16,
    parameters: [f64; PARAMETERS],
    ours: u16,
    theirs: u16,
    mano_ours: bool,
) -> f64 {
    let params = Params::from_values(&parameters);
    py.detach(|| win_table(eight, target, &params).chance(ours, theirs, mano_ours))
}

/// Monte Carlo CFR on the abstract hand of `cfr`, for the rules given and the
/// expert whose discards and table of winning chances it uses.
#[pyclass(module = "noaimus._core")]
struct RawCfr {
    trainer: crate::cfr::Trainer,
}

#[pymethods]
impl RawCfr {
    #[new]
    /// `abstraction` is "v1", "v2" or "full"; `exploit`, the share of hands in
    /// which the explorer's opponents play as the expert.
    #[pyo3(signature = (eight, target, parameters, seed_key, threads=None, abstraction="v2", exploit=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        eight: bool,
        target: u16,
        parameters: [f64; PARAMETERS],
        seed_key: Vec<u32>,
        threads: Option<usize>,
        abstraction: &str,
        exploit: f64,
    ) -> PyResult<Self> {
        let abstraction = crate::cfr::Abstraction::named(abstraction)
            .ok_or_else(|| PyValueError::new_err("the abstraction is v1, v2 or full"))?;
        if !(0.0..=1.0).contains(&exploit) {
            return Err(PyValueError::new_err("exploit is a share, between 0 and 1"));
        }
        let params = Params::from_values(&parameters);
        let rules = py.detach(|| crate::cfr::Rules::new(eight, target, params, abstraction));
        let threads = threads_or_all(threads);
        Ok(Self {
            trainer: crate::cfr::Trainer::new(rules, &seed_key, threads, exploit),
        })
    }

    /// Train for `iterations` more hands.
    fn train(&mut self, py: Python<'_>, iterations: u64) {
        let trainer = &mut self.trainer;
        py.detach(|| trainer.train(iterations));
    }

    #[getter]
    fn iterations(&self) -> u64 {
        self.trainer.iterations
    }

    #[getter]
    fn infosets(&self) -> usize {
        self.trainer.infosets()
    }

    /// The average strategy so far.
    fn policy(&self) -> RawPolicy {
        RawPolicy {
            policy: self.trainer.policy(),
        }
    }

    /// For each pair, the chance of winning of a best response to the average
    /// strategy, trained for `iterations` hands and measured over `hands`; see
    /// `cfr::exploitability`.
    fn exploitability(
        &self,
        py: Python<'_>,
        iterations: u64,
        hands: u32,
        seed_key: Vec<u32>,
    ) -> (f64, f64) {
        let trainer = &self.trainer;
        let [a, b] = py.detach(|| {
            let policy = trainer.policy();
            crate::cfr::exploitability(
                &trainer.rules,
                &policy,
                iterations,
                hands,
                &seed_key,
                trainer.threads,
            )
        });
        (a, b)
    }
}

/// The threads to use: as many as asked, or one per core.
fn threads_or_all(threads: Option<usize>) -> usize {
    threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// A policy for the abstract hand of `cfr`.
#[pyclass(module = "noaimus._core")]
struct RawPolicy {
    policy: crate::cfr::Policy,
}

#[pymethods]
impl RawPolicy {
    /// The policy saved at `path`.
    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let mut file = std::fs::File::open(&path)?;
        let policy = crate::cfr::Policy::load(&mut std::io::BufReader::new(&mut file))?;
        Ok(Self { policy })
    }

    fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
        let file = std::fs::File::create(&path)?;
        let mut out = std::io::BufWriter::new(file);
        self.policy.save(&mut out)?;
        Ok(())
    }

    #[getter]
    fn infosets(&self) -> usize {
        self.policy.strategy.len()
    }

    /// The version of the abstraction the policy is for: "v1", "v2" or "full".
    #[getter]
    fn abstraction(&self) -> &'static str {
        self.policy.abstraction.name()
    }

    /// For each pair, the chance of winning of a best response to this policy,
    /// under the rules and expert given; see `cfr::exploitability`.
    #[allow(clippy::too_many_arguments)]
    fn exploitability(
        &self,
        py: Python<'_>,
        eight: bool,
        target: u16,
        parameters: [f64; PARAMETERS],
        iterations: u64,
        hands: u32,
        seed_key: Vec<u32>,
    ) -> (f64, f64) {
        let params = Params::from_values(&parameters);
        let policy = &self.policy;
        let [a, b] = py.detach(|| {
            let rules = crate::cfr::Rules::new(eight, target, params, policy.abstraction);
            let threads = threads_or_all(None);
            crate::cfr::exploitability(&rules, policy, iterations, hands, &seed_key, threads)
        });
        (a, b)
    }

    /// What the seat whose position this is would play, as a code, drawn with
    /// the seed given; None if the abstraction makes no choice there, as for a
    /// discard, or the policy has never met the information set.
    fn act(&self, position: &RawPosition, seed_key: Vec<u32>) -> PyResult<Option<u64>> {
        let (game, moves, mus_rounds) = position.position.table().map_err(PyValueError::new_err)?;
        let mut rng = Mt::from_key(&seed_key);
        let action = crate::cfr::decide(&self.policy, &game, &moves, mus_rounds, &mut rng);
        Ok(action.map(Action::code))
    }

    /// The policy's chance of each choice open to the seat whose position this
    /// is, as (code, probability); None where `act` would give None.
    fn strategy(&self, position: &RawPosition) -> PyResult<Option<Vec<(u64, f64)>>> {
        let (game, moves, mus_rounds) = position.position.table().map_err(PyValueError::new_err)?;
        let found = crate::cfr::strategy(&self.policy, &game, &moves, mus_rounds);
        Ok(found.map(|choices| {
            choices
                .into_iter()
                .map(|(action, chance)| (action.code(), chance))
                .collect()
        }))
    }
}

/// Play `games` games of uniformly random legal actions, for timing the engine.
/// Returns the number of actions taken and of hands played.
#[pyfunction]
fn play_random(py: Python<'_>, games: u32, seed_key: Vec<u32>) -> (u64, u64) {
    py.detach(|| {
        let mut rng = Mt::from_key(&seed_key);
        let config = Config {
            eight: true,
            target: 40,
            starting_score: [0, 0],
            starting_mano: None,
        };
        let (mut steps, mut hands) = (0, 0);
        for game_number in 0..games {
            let mut game = Game::new(config, &[game_number], None);
            while game.current_player().is_some() {
                let actions = game.legal_actions();
                let action = actions[rng.below(actions.len() as u32) as usize];
                game.step(action).expect("a legal action");
                steps += 1;
            }
            hands += u64::from(game.hand_number) + 1;
        }
        (steps, hands)
    })
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RawGame>()?;
    module.add_class::<RawExpert>()?;
    module.add_class::<RawPosition>()?;
    module.add_function(wrap_pyfunction!(search, module)?)?;
    module.add_function(wrap_pyfunction!(deal_worlds, module)?)?;
    module.add_function(wrap_pyfunction!(ismcts, module)?)?;
    module.add_function(wrap_pyfunction!(win_chance, module)?)?;
    module.add_class::<RawCfr>()?;
    module.add_class::<RawPolicy>()?;
    module.add_function(wrap_pyfunction!(play_random, module)?)?;
    Ok(())
}
