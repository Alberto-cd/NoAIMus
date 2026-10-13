# Mus rules

Mus is played with many regional variations. This document fixes the version NoAIMus implements, so that the environment, the agents and the analysis all agree on what a legal game is. Spanish terms are kept where they are the usual name for a concept.

## Configurable options

| Option | Values | Default |
| --- | --- | --- |
| Kings | `8 reyes` or `4 reyes` | `8 reyes` |
| Game target | 30 or 40 stones | 40 |

Everything else in this document is fixed.

## Players and deck

- Four players in two pairs. Partners sit opposite each other.
- Play runs counter-clockwise. The player to the dealer's right is the **mano** and speaks first in everything. The dealer is the **postre** and speaks last. The mano role moves one seat to the right after every hand.
- The deck is the 40-card Spanish deck: four suits (oros, copas, espadas, bastos), each with 1 (as), 2, 3, 4, 5, 6, 7, sota (10), caballo (11) and rey (12). **Suits never matter.**

### Card ranks and values

Each card has a *rank* (used in grande, chica and pares) and a *point value* (used in juego and punto).

**8 reyes** — 3s are kings and 2s are aces in every respect, so there are eight kings and eight aces.

| Card | Rey, 3 | Caballo | Sota | 7 | 6 | 5 | 4 | As, 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rank (high to low) | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
| Point value | 10 | 10 | 10 | 7 | 6 | 5 | 4 | 1 |

**4 reyes** — every card keeps its own rank and value.

| Card | Rey | Caballo | Sota | 7 | 6 | 5 | 4 | 3 | 2 | As |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rank (high to low) | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
| Point value | 10 | 10 | 10 | 7 | 6 | 5 | 4 | 3 | 2 | 1 |

## Structure of a hand

1. **Deal** — each player receives four cards.
2. **Mus** — players may discard and draw, repeatedly, until someone stops it.
3. **Four lances**, always in this order: grande, chica, pares, juego (or punto).
4. **Scoring** — accepted bets and hand bonuses are counted, in lance order.

A game is a sequence of hands that ends the moment a pair reaches the game target.

## The mus phase

Starting with the mano and going in turn order, each player says **mus** (I want to change cards) or **no hay mus** (I do not).

- As soon as one player says *no hay mus*, the phase ends and the lances begin with the cards everyone holds.
- If all four say *mus*, each player discards between one and four cards and is dealt the same number of replacements. The phase then starts again.
- If the stock runs out, the discards are shuffled to form a new stock.

How many cards each player discards is public. Which cards they discarded is not.

## The four lances

In every lance, hands are compared between the two pairs: the best single hand decides which pair wins. **Ties are won by the player closest to the mano in turn order** (the mano themself wins all their ties).

### Grande

The hand with the highest cards wins. Compare each hand's highest-ranked card; if equal, the second highest, and so on.

### Chica

The reverse: the hand with the lowest cards wins. Compare each hand's lowest-ranked card; if equal, the second lowest, and so on.

### Pares

Before any betting, each player in turn order declares truthfully whether they hold pares. The declaration is mandatory, not a choice.

| Combination | Meaning | Bonus |
| --- | --- | --- |
| Par | Two cards of the same rank | 1 |
| Medias | Three cards of the same rank | 2 |
| Duples | Two pairs (four of a kind counts as duples) | 3 |

Duples beat medias, medias beat a par. Within the same combination, the higher rank wins; for duples, compare the higher pair first, then the lower.

- If no one has pares, the lance is skipped.
- If only one pair has pares, there is no betting, and that pair scores its bonuses at the end of the hand.
- If both pairs have pares, the players holding pares bet. A player without pares takes no part.

### Juego

A player has juego if the point values of their four cards add up to 31 or more. As in pares, each player declares truthfully in turn order.

Juego hands rank, best to worst: **31, 32, 40, 37, 36, 35, 34, 33**.

| Juego | Bonus |
| --- | --- |
| 31 | 3 |
| Any other | 2 |

The same three cases apply as in pares: skipped for betting if only one pair has juego (they score their bonuses), and bet between the players who hold juego if both pairs do.

### Punto

If **no one** has juego, the lance is played as punto instead. All four players take part, and the hand with the highest total (30 is the best possible) wins. The bonus for winning punto is 1.

## Betting

Each lance has its own betting round. The mano speaks first, then play continues in turn order.

| Action | Meaning |
| --- | --- |
| Paso | No bet. |
| Envido | Open a bet of 2 stones. |
| Raise (*N más*) | Raise the current bet by N stones. |
| Órdago | Bet the entire game. |
| Quiero | Accept the current bet. |
| No quiero | Reject the current bet. |

A bet is made against the opposing pair, and either opponent may respond; the bet is rejected only when both decline. How this is turned into a strict sequence of single-player turns is an environment design matter — see [ENVIRONMENT.md](ENVIRONMENT.md).

Outcomes of a betting round:

- **Everyone passes** (*en paso*) — the lance is settled at the end of the hand for 1 stone in grande, chica and punto. In pares and juego nothing is added beyond the bonuses.
- **Bet rejected** — the betting pair immediately takes the amount that stood before the rejected bet: 1 stone if the opening bet was rejected, otherwise the last accepted amount. In pares and juego, the pair that wins the lance still scores its bonuses at the end.
- **Bet accepted** — the stake stays hidden on the table and goes to the pair that wins the lance at the end of the hand.
- **Órdago accepted** — hands are shown at once, and the pair that wins that lance wins the game.
- **Órdago rejected** — treated like any rejected bet.

## Scoring a hand

Stones from rejected bets are taken as they happen. After the fourth lance, the hands are shown and the rest is counted **strictly in order**: grande, chica, pares, juego/punto.

For each lance, the winning pair collects:

- the accepted stake, or 1 stone if grande, chica or punto went *en paso*; and
- in pares and juego, the bonuses of **both** partners' hands — the losing pair scores nothing for the lance, even if it holds pares or juego.

The order matters: the game ends at the instant a pair reaches the target, so a pair can win on grande before the opponents' juego is ever counted.

## Winning

The first pair to reach the game target (30 or 40 stones) wins the game. Stones beyond the target are ignored.

Matches made of several games (best of N) are a tournament concern and are handled by the evaluation code, not by the rules engine.

## Out of scope

These exist in real play but are not part of the rules engine:

- **Señas** — the conventional signals partners use to tell each other what they hold. They may be added later as an optional communication channel; see [ENVIRONMENT.md](ENVIRONMENT.md).
- **Regional variants** such as *la real* (three 7s and a sota as the best 31) or *mus corrido*.
- **Speech play** — table talk, deliberately misleading comments, and the etiquette around them.
