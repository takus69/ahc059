use proconio::input;
use itertools::Itertools;
use std::collections::{BTreeMap, HashMap, VecDeque};
use rand::{thread_rng, Rng, SeedableRng};
use std::time::{Duration, Instant};
use rand::rngs::StdRng;

type Pos = (usize, usize);

#[derive(Clone, Debug)]
struct CardPair {
    id: usize,
    pos1: Pos,
    pos2: Pos,
}

struct StackPlan {
    id: usize,
    stack_pos: Pos,
    pickup_pos: Pos,
}

fn dist(a: Pos, b: Pos) -> usize {
    a.0.abs_diff(b.0) + a.1.abs_diff(b.1)
}

fn move_to(from: Pos, to: Pos) -> (Vec<char>, Vec<Pos>) {
    let mut ops = Vec::new();
    let mut path = Vec::new();
    let mut cur = from;
    while cur.0 < to.0 {
        cur.0 += 1;
        ops.push('D');
        path.push(cur);
    }
    while cur.0 > to.0 {
        cur.0 -= 1;
        ops.push('U');
        path.push(cur);
    }
    while cur.1 < to.1 {
        cur.1 += 1;
        ops.push('R');
        path.push(cur);
    }
    while cur.1 > to.1 {
        cur.1 -= 1;
        ops.push('L');
        path.push(cur);
    }
    
    (ops, path)
}

#[derive(Clone)]
struct Input {
    n: usize,
    a: Vec<Vec<usize>>,
}

impl Input {
    fn parse_input() -> Self {
        input! {
            n: usize,
            a: [[usize; n]; n],
        }

        Self { n, a }
    }
}

struct Solver {
    input: Input,
    ops: Vec<char>,
    x: usize,
}


impl Solver {
    fn new(input: &Input) -> Self {
        Self { input: input.clone(), ops: Vec::new(), x: input.n*input.n }
    }

    fn solve(&mut self) {
        let n = self.input.n;

        let board = self.input.a.clone();
        let mut card_positions: BTreeMap<usize, Vec<Pos>> = BTreeMap::new();
        for i in 0..n {
            for j in 0..n {
                card_positions.entry(board[i][j]).or_default().push((i, j));
            }
        }

        let mut pairs: Vec<CardPair> = Vec::new();
        for (&card, pos_list) in &card_positions {
            let (p1, p2) = (pos_list[0], pos_list[1]);
            pairs.push(CardPair { id: card, pos1: p1, pos2: p2 });
        }

        // 焼きなまし
        let order = self.greedy_initial_order(&pairs);
        let order = self.simulated_annealing(&order, &mut pairs, 1.9);

        // StackPlan を構築（pos1を積む、pos2を回収と固定）
        let mut plans = Vec::new();
        for &i in &order {
            let pair = &pairs[i];
            plans.push(StackPlan {
                id: pair.id,
                stack_pos: pair.pos1,
                pickup_pos: pair.pos2,
            });
        }

        // 操作列構築
        let mut ops = Vec::new();
        let mut deck = VecDeque::new();
        let mut x = n * n;
        let mut cur = (0, 0);

        // 積むフェーズ（逆順）
        for plan in plans.iter().rev() {
            let (mut move_ops, _) = move_to(cur, plan.stack_pos);
            ops.append(&mut move_ops);
            ops.push('Z');
            deck.push_front(plan.id);
            cur = plan.stack_pos;
        }

        // 回収フェーズ（順方向）
        for plan in &plans {
            let (mut move_ops, _) = move_to(cur, plan.pickup_pos);
            ops.append(&mut move_ops);
            ops.push('Z');
            assert_eq!(deck.front(), Some(&plan.id));
            deck.pop_front();
            x -= 2;
            cur = plan.pickup_pos;
        }

        self.ops = ops;
        self.x = x;

    }

    fn greedy_initial_order(&self, pairs: &[CardPair]) -> Vec<usize> {
        let mut used = vec![false; pairs.len()];
        let mut order = Vec::with_capacity(pairs.len());
        let mut cur = (0, 0);

        for _ in 0..pairs.len() {
            let mut best_idx = None;
            let mut best_dist = usize::MAX;

            for (i, pair) in pairs.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let d = dist(cur, pair.pos1); // 積む位置までの距離
                if d < best_dist {
                    best_dist = d;
                    best_idx = Some(i);
                }
            }

            let i = best_idx.unwrap();
            used[i] = true;
            order.push(i);
            cur = pairs[i].pos2; // 回収位置に移動したと仮定して次の探索へ
        }

        order
    }

    fn simulated_annealing(&self, order: &Vec<usize>, pairs_input: &mut Vec<CardPair>, time_limit: f64) -> Vec<usize> {
        let start_time = Instant::now();
        let mut rng = StdRng::seed_from_u64(42);

        // let mut order: Vec<usize> = (0..pairs_input.len()).collect();
        let mut order = order.clone();
        let mut pairs: Vec<CardPair> = pairs_input.to_vec();
        let mut best_order = order.clone();
        let mut best_pairs = pairs.clone();

        let mut best_score = self.compute_total_distance(&order, &pairs);
        let mut current_score = best_score;

        let t0 = 1e3_f64;
        let t1 = 1e-1_f64;

        let mut iter = 0;
        while start_time.elapsed().as_secs_f64() < time_limit {
            iter += 1;

            let elapsed = start_time.elapsed().as_secs_f64();
            let progress = elapsed / time_limit;
            let t = t0.powf(1.0 - progress) * t1.powf(progress);

            let mut delta = 0isize;
            let mut action = "";

            // ランダムに操作を選ぶ：swap or flip
            if rng.gen_bool(0.5) {
                // swap order[i] <-> order[j]
                let i = rng.gen_range(0..order.len());
                let mut j = rng.gen_range(0..order.len());
                while j == i {
                    j = rng.gen_range(0..order.len());
                }

                delta = self.compute_swap_delta(&order, &pairs, i, j);
                let accept = delta <= 0 || rng.gen_bool((-delta as f64 / t).exp().min(1.0));

                if accept {
                    let before = self.compute_total_distance(&order, &pairs);
                    order.swap(i, j);
                    let after = self.compute_total_distance(&order, &pairs);
                    assert!(current_score==before);
                    current_score = (current_score as isize + delta) as usize;
                    if current_score < best_score {
                        eprintln!("Update swap: {} => {}", best_score, current_score);
                        best_score = current_score;
                        best_order = order.clone();
                        best_pairs = pairs.clone();
                    }
                }
            } else if rng.gen_bool(1.0) {
                // --- reverse 区間 ---
                let mut i = rng.gen_range(0..order.len());
                let mut j = rng.gen_range(0..order.len());
                if i > j { std::mem::swap(&mut i, &mut j); }

                // before
                let before = current_score;

                // apply
                // order[i..=j].reverse();

                // after
                // let after = self.compute_total_distance(&order, &pairs);

                // let delta = after as isize - before as isize;
                // let accept = delta <= 0 || rng.gen_bool((-delta as f64 / t).exp().min(1.0));

                // delta
                let delta = self.compute_reverse_delta(&order, &pairs, i, j);
                let accept = delta <= 0 || rng.gen_bool((-delta as f64 / t).exp().min(1.0));

                if accept {
                    // apply
                    // current_score = after;
                    current_score = (current_score as isize + delta) as usize;
                    order[i..=j].reverse();
                    if current_score < best_score {
                        eprintln!("Update reverse: {} => {}", best_score, current_score);
                        // let before = self.compute_total_distance(&order, &pairs);
                        best_score = current_score;
                        best_order = order.clone();
                        best_pairs = pairs.clone();
                        let after = self.compute_total_distance(&order, &pairs);
                        assert!(current_score==after, "i: {}, j: {}, diff: {}, comp: {}", i, j, current_score, after);

                    }
                } else {
                    // rollback
                    // order[i..=j].reverse();
                }
            } else {
                // 積む側を反転
                let i = rng.gen_range(0..order.len());
                let k = order[i]; // 反転対象のカード番号

                // 差分前のスコア
                let mut before = 0;

                // 積むフェーズ（逆順）: i+1 → i → i-1
                if i + 1 < order.len() {
                    let from = pairs[order[i + 1]].pos1;
                    let to = pairs[order[i]].pos1;
                    before += dist(from, to);
                }
                if i > 0 {
                    let from = pairs[order[i]].pos1;
                    let to = pairs[order[i - 1]].pos1;
                    before += dist(from, to);
                }

                // 回収フェーズ（順方向）: i-1 → i → i+1
                if i > 0 {
                    let from = pairs[order[i - 1]].pos2;
                    let to = pairs[order[i]].pos2;
                    before += dist(from, to);
                }
                if i + 1 < order.len() {
                    let from = pairs[order[i]].pos2;
                    let to = pairs[order[i + 1]].pos2;
                    before += dist(from, to);
                }

                // 反転
                pairs[k] = CardPair {
                    id: pairs[k].id,
                    pos1: pairs[k].pos2,
                    pos2: pairs[k].pos1,
                };

                // 差分後のスコア（同じ構造で再計算！）
                let mut after = 0;

                // 積むフェーズ（逆順）
                if i + 1 < order.len() {
                    let from = pairs[order[i + 1]].pos1;
                    let to = pairs[order[i]].pos1;
                    after += dist(from, to);
                }
                if i > 0 {
                    let from = pairs[order[i]].pos1;
                    let to = pairs[order[i - 1]].pos1;
                    after += dist(from, to);
                }

                // 回収フェーズ（順方向）
                if i > 0 {
                    let from = pairs[order[i - 1]].pos2;
                    let to = pairs[order[i]].pos2;
                    after += dist(from, to);
                }
                if i + 1 < order.len() {
                    let from = pairs[order[i]].pos2;
                    let to = pairs[order[i + 1]].pos2;
                    after += dist(from, to);
                }

                let delta = after as isize - before as isize;
                let accept = delta <= 0 || rng.gen_bool((-delta as f64 / t).exp().min(1.0));

                if accept {
                    current_score = (current_score as isize + delta) as usize;
                    if current_score < best_score {
                        eprintln!("Update flip: {} => {}", best_score, current_score);
                        best_score = current_score;
                        best_order = order.clone();
                        best_pairs = pairs.clone();
                    }
                } else {
                    // 差分が悪かったので元に戻す
                    pairs[k] = CardPair {
                        id: pairs[k].id,
                        pos1: pairs[k].pos2,
                        pos2: pairs[k].pos1,
                    };
                }

            }
        }

        // 最良の順序とペアを反映
        eprintln!("SA iterations: {}", iter);
        *pairs_input = best_pairs;
        best_order
    }

    /// ペア順序に基づくスコアを計算（移動距離の合計）
    fn compute_total_distance(&self, order: &[usize], pairs: &[CardPair]) -> usize {
        let mut total = 0;
        let mut cur = (0, 0);

        // 積むフェーズ（逆順）
        for &i in order.iter().rev() {
            let stack_pos = pairs[i].pos1;
            total += dist(cur, stack_pos);
            cur = stack_pos;
        }

        // 回収フェーズ（順方向）
        for &i in order.iter() {
            let pickup_pos = pairs[i].pos2;
            total += dist(cur, pickup_pos);
            cur = pickup_pos;
        }

        total
    }

    /// 差分スコアを計算（i番目とj番目をswapしたときの差分）
    fn compute_swap_delta(
        &self,
        order: &[usize],
        pairs: &[CardPair],
        i: usize,
        j: usize,
    ) -> isize {
        let mut affected = vec![i];
        if i > 0 { affected.push(i - 1); }
        if i + 1 < order.len() { affected.push(i + 1); }
        affected.push(j);
        if j > 0 { affected.push(j - 1); }
        if j + 1 < order.len() { affected.push(j + 1); }

        affected.sort_unstable();
        affected.dedup();

        let mut before = 0;
        let mut after = 0;

        let mut cur = (0, 0);
        let mut pos_map = |idx: usize, ord: &[usize]| -> (Pos, Pos) {
            let pair = &pairs[ord[idx]];
            (pair.pos1, pair.pos2)
        };

        // 前の位置を記録しておく
        let mut positions = Vec::new();
        for &idx in &affected {
            let (stack_pos, pickup_pos) = pos_map(idx, order);
            positions.push((idx, stack_pos, pickup_pos));
        }

        // スコア計算（before）
        let mut cur = (0, 0);
        for &idx in affected.iter().rev() {
            let stack_pos = pairs[order[idx]].pos1;
            before += dist(cur, stack_pos);
            cur = stack_pos;
        }
        for &idx in affected.iter() {
            let pickup_pos = pairs[order[idx]].pos2;
            before += dist(cur, pickup_pos);
            cur = pickup_pos;
        }

        // swapしてafter計算
        let mut new_order = order.to_vec();
        new_order.swap(i, j);

        let mut cur = (0, 0);
        for &idx in affected.iter().rev() {
            let stack_pos = pairs[new_order[idx]].pos1;
            after += dist(cur, stack_pos);
            cur = stack_pos;
        }
        for &idx in affected.iter() {
            let pickup_pos = pairs[new_order[idx]].pos2;
            after += dist(cur, pickup_pos);
            cur = pickup_pos;
        }

        after as isize - before as isize
    }

    fn compute_reverse_delta(
        &self,
        order: &[usize],
        pairs: &[CardPair],
        i: usize,
        j: usize,
    ) -> isize {
        let n = order.len();

        // before 計算
        let mut before = 0;
        // 積むフェーズ（逆順）
        let pre = if i==0 { pairs[order[i]].pos1 } else { pairs[order[i-1]].pos1 };
        before += dist(pre, pairs[order[i]].pos1);
        let next = if j==n-1 { (0, 0) } else { pairs[order[j+1]].pos1 };
        before += dist(next, pairs[order[j]].pos1);

        // 回収フェーズ（順方向）
        if i == 0 {
            before += dist(pairs[order[i]].pos2, pairs[order[i]].pos1);
        } else {
            before += dist(pairs[order[i]].pos2, pairs[order[i-1]].pos2);
        }
        if j < n-1 {
            before += dist(pairs[order[j]].pos2, pairs[order[j+1]].pos2);
        }

        let mut after = 0;
        // 積むフェーズ（逆順）
        if i > 0 {
            after += dist(pre, pairs[order[j]].pos1);
        }
        after += dist(next, pairs[order[i]].pos1);

        // 回収フェーズ（順方向）
        if i == 0 {
            after += dist(pairs[order[j]].pos2, pairs[order[j]].pos1);
        } else {
            after += dist(pairs[order[j]].pos2, pairs[order[i-1]].pos2);
        }
        if j < n-1 {
            after += dist(pairs[order[i]].pos2, pairs[order[j+1]].pos2);
        }

        after as isize - before as isize
    }

    fn ans(&self) {
        println!("{}", self.ops.iter().join(" "));
    }

    fn score(&self) -> usize {
        let n = self.input.n;
        let mut move_cnt = 0;
        for &c in self.ops.iter() {
            if c != 'Z' && c != 'X' {
                move_cnt += 1;
            }
        }
        eprintln!("n: {}, x: {}, move_cnt: {}", n, self.x, move_cnt);
        if self.x == 0 {
            n*n + 2*n*n*n - move_cnt
        } else {
            n*n - self.x
        }
        
    }

    fn result(&self) {
        eprintln!("{{ \"score\": {} }}", self.score());
    }
}

fn main() {
    let input = Input::parse_input();
    let mut solver = Solver::new(&input);

    solver.solve();

    solver.ans();
    solver.result();
}
