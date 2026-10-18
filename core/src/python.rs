//! The Python module `noaimus._core`. `noaimus.core` wraps it in the interface of
//! the Python engine.
//!
//! Actions cross as integer codes: the kind in the low four bits, in the order of
//! `Action`'s variants, and its argument above them, the stones of an envido or the
//! card mask of a discard. Cards are indices into `full_deck()`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::cards::Hand;
use crate::game::{Action, Config, Game};
use crate::hands::LANCES;
use crate::mt::Mt;

fn encode(action: Action) -> u64 {
    match action {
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

fn decode(code: u64) -> Option<Action> {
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
    .filter(|action| encode(*action) == code)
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

    /// Deal the hidden cards differently: new hands, by seat, and a new stock, top
    /// card first. The discard pile stays.
    fn set_cards(&mut self, hands: [Vec<u8>; 4], stock: Vec<u8>) -> PyResult<()> {
        if hands.iter().any(|cards| cards.len() > 4) {
            return Err(PyValueError::new_err("a hand holds at most four cards"));
        }
        let hands = hands.map(|cards| Hand::from_slice(&cards));
        self.game
            .set_cards(hands, &stock)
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
    module.add_function(wrap_pyfunction!(play_random, module)?)?;
    Ok(())
}
