//! Information-set Monte Carlo tree search, from one seat's point of view.
//!
//! Each iteration deals a world, as determinised Monte Carlo does, and walks a
//! tree of the seat's own decisions in it. A node is an information set of the
//! seat: what it has seen since the search began, the others' moves as the table
//! saw them and its own hand after each draw. So different worlds share a node
//! exactly when the seat could not tell them apart there, and the seat plans its
//! later decisions in the hand knowing only what it would know then.
//!
//! The other three seats play as the blueprint, the expert or a CFR policy, in
//! the world dealt: partners and opponents are a model, not players the search
//! optimises for. The tree covers the current hand; beyond it, and below the
//! newest node, the blueprint plays out.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::blueprint::{Blueprint, Players};
use crate::game::{Action, Game};
use crate::mt::Mt;
use crate::search::{Objective, play_out, sample, score};
use crate::world::{Model, Position, World};

/// How a search is run.
pub struct Settings<'a> {
    pub blueprint: Blueprint<'a>,
    pub objective: Objective,
    /// The UCB1 exploration constant, for values scaled to about one unit.
    pub exploration: f64,
    pub iterations: usize,
    pub budget: Option<Duration>,
    pub slip: Option<f64>,
    /// The bet sizes tried, besides órdago.
    pub bets: Vec<u8>,
}

/// One of the seat's actions at a node, with what followed it.
struct Edge {
    action: Action,
    visits: u32,
    total: f64,
    squares: f64,
    /// By what the seat saw next, the node it led to.
    next: HashMap<Vec<u64>, usize>,
}

#[derive(Default)]
struct Node {
    visits: u32,
    edges: Vec<Edge>,
}

/// What the search found at the root: each action tried, how often, and the mean
/// and variance of its values.
pub struct Root {
    pub actions: Vec<(Action, u32, f64, f64)>,
    pub iterations: usize,
    /// Iterations dropped because a node's action could not be played.
    pub lost: usize,
}

// Worlds are dealt in batches, so that a time budget can stop the search.
const BATCH: usize = 8;

// A move as the seat saw it, as a code: a discard is only how many cards went,
// with the kind 8, as in a position's history.
fn seen(action: Action) -> u64 {
    match action {
        Action::Discard(mask) => 8 | u64::from(mask.count_ones()) << 4,
        other => other.code(),
    }
}

// What the seat sees of the game when its turn comes, besides the moves: its own
// hand, which changes after a draw, as a code of the kind 9, and the phase, the
// lance and who declared pares and juego, as a code of the kind 10. A lance that
// one pair holds alone is closed without a move, so the moves alone do not say
// where the hand is.
fn table(game: &Game, seat: u8) -> [u64; 2] {
    let mask = game.hands[seat as usize]
        .as_slice()
        .iter()
        .fold(0u64, |m, &c| m | 1 << c);
    let declared = |d: Option<[bool; 4]>| {
        d.map_or(0, |d| {
            16 | d
                .iter()
                .enumerate()
                .fold(0, |m, (i, &b)| m | u64::from(b) << i)
        })
    };
    let lance = game.lance.map_or(0, |l| l as u64 + 1);
    let state = 10
        | (game.phase as u64) << 4
        | lance << 8
        | declared(game.pares_declared) << 12
        | declared(game.juego_declared) << 20;
    [9 | mask << 4, state]
}

pub fn search(position: &Position, settings: &Settings, rng: &mut Mt) -> Result<Root, String> {
    let layout = position.layout()?;
    let model = settings.slip.map(|slip| Model {
        blueprint: settings.blueprint,
        slip,
    });
    // Stones are counted in units of about one lance's worth.
    let scale = match settings.objective {
        Objective::Stones => 5.0,
        Objective::Game | Objective::Chance(_) => 1.0,
    };
    let start = Instant::now();
    let mut nodes = vec![Node::default()];
    let (mut done, mut lost) = (0, 0);
    'search: while done < settings.iterations.max(1) {
        let count = BATCH.min(settings.iterations.max(1) - done);
        for world in sample(position, &layout, model.as_ref(), count, rng)? {
            if done > 0 && settings.budget.is_some_and(|b| start.elapsed() >= b) {
                break 'search;
            }
            let key = [rng.next_u32(), rng.next_u32()];
            if iterate(&mut nodes, world, position.seat, settings, scale, key) {
                done += 1;
            } else {
                lost += 1;
                if lost > 10 * settings.iterations.max(1) {
                    return Err("the tree's nodes do not fix the legal actions".into());
                }
            }
        }
    }
    let actions = nodes[0]
        .edges
        .iter()
        .map(|e| {
            let n = f64::from(e.visits.max(1));
            let mean = e.total / n;
            let variance = if e.visits > 1 {
                ((e.squares - n * mean * mean) / (n - 1.0)).max(0.0)
            } else {
                0.0
            };
            (e.action, e.visits, mean, variance)
        })
        .collect();
    Ok(Root {
        actions,
        iterations: done,
        lost,
    })
}

/// The actions the seat considers: every legal one but the bet sizes not tried.
fn candidates(game: &Game, bets: &[u8]) -> Vec<Action> {
    game.legal_actions()
        .into_iter()
        .filter(|a| !matches!(a, Action::Envido(n) if !bets.contains(n)))
        .collect()
}

/// The edge to follow: one never tried, in order, or else the best by UCB1.
fn select(node: &Node, exploration: f64, scale: f64) -> usize {
    if let Some(i) = node.edges.iter().position(|e| e.visits == 0) {
        return i;
    }
    let ln = f64::from(node.visits).ln();
    let ucb = |e: &Edge| {
        let n = f64::from(e.visits);
        e.total / n / scale + exploration * (ln / n).sqrt()
    };
    let mut best = 0;
    for (i, edge) in node.edges.iter().enumerate() {
        if ucb(edge) > ucb(&node.edges[best]) {
            best = i;
        }
    }
    best
}

fn iterate(
    nodes: &mut Vec<Node>,
    world: World,
    seat: u8,
    settings: &Settings,
    scale: f64,
    key: [u32; 2],
) -> bool {
    let mut game = world.game;
    let mut players = Players::new(
        settings.blueprint,
        key,
        &game,
        &world.moves,
        world.mus_rounds,
    );
    let before = game.scores;
    let hand = game.hand_number;
    let mut path: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    loop {
        if nodes[at].edges.is_empty() {
            nodes[at].edges = candidates(&game, &settings.bets)
                .into_iter()
                .map(|action| Edge {
                    action,
                    visits: 0,
                    total: 0.0,
                    squares: 0.0,
                    next: HashMap::new(),
                })
                .collect();
        }
        let i = select(&nodes[at], settings.exploration, scale);
        path.push((at, i));
        let fresh = nodes[at].edges[i].visits == 0;
        if players.step(&mut game, nodes[at].edges[i].action).is_err() {
            // The node's key missed something public that sets the legal
            // actions; this world teaches nothing about it.
            return false;
        }
        // The others play until it is the seat's turn again in this hand.
        let mut saw = Vec::new();
        while let Some(player) = game.current_player() {
            if player == seat || game.hand_number != hand {
                break;
            }
            let action = players.act(&game);
            saw.push(seen(action));
            players
                .step(&mut game, action)
                .expect("the blueprint plays legal actions");
        }
        let ended = game.current_player().is_none() || game.hand_number != hand;
        if ended || fresh {
            break;
        }
        saw.extend(table(&game, seat));
        let next = match nodes[at].edges[i].next.get(&saw) {
            Some(&next) => next,
            None => {
                nodes.push(Node::default());
                let next = nodes.len() - 1;
                nodes[at].edges[i].next.insert(saw, next);
                next
            }
        };
        at = next;
    }
    play_out(&mut game, &mut players, hand, settings.objective);
    let value = score(&game, before, seat, settings.objective);
    for (node, edge) in path {
        nodes[node].visits += 1;
        let edge = &mut nodes[node].edges[edge];
        edge.visits += 1;
        edge.total += value;
        edge.squares += value * value;
    }
    true
}
