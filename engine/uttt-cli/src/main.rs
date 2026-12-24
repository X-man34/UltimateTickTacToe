//! `uttt-cli engine` answers engine protocol requests on stdin (see the library docs).
//! `uttt-cli bench [seconds] [threads...]` measures search speed from the empty board.

use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

use uttt_core::Board;
use uttt_mcts::{Search, SearchConfig};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("engine") => engine(),
        Some("bench") => bench(&args[1..]),
        Some("tournament") => tournament(&args[1..]),
        Some("versus") => versus(&args[1..]),
        Some("selfplay") => selfplay(&args[1..]),
        _ => {
            eprintln!("usage: uttt-cli engine              JSON-lines engine protocol on stdin/stdout");
            eprintln!("       uttt-cli bench [s] [threads...] iterations per second from the empty board");
            eprintln!("       uttt-cli tournament <presets.json> [--games N] [--jobs N] [--pairs adjacent|all] [--only id,id]");
            eprintln!("                  [--min-score S] [--models dir] [--out results.json]   checks that each opponent beats the one before it");
            eprintln!("       uttt-cli tournament <presets.json> --against ID ...   every preset plays ID (a calibration sweep)");
            eprintln!("       uttt-cli versus --a BIN --b BIN [--games N] [--iterations N | --time-ms N] [--threads N] [--jobs N] [--policy FILE]");
            eprintln!("                  [--a-extra JSON] [--b-extra JSON]   (request fields for one side only)");
            eprintln!("       uttt-cli selfplay --out DIR [--games N] [--iterations N | --time-ms N] [--policy FILE] [--jobs N]");
            eprintln!("                  [--threads N] [--sampled-plies 8] [--minutes M] [--seed S]   training games as .utg files");
            eprintln!("                  two engine binaries play each other over the protocol (tools/engine_check.sh)");
            std::process::exit(2);
        }
    }
}

fn engine() {
    let mut networks = uttt_cli::Networks::default();
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let answer = uttt_cli::handle(&line, &mut networks);
        if writeln!(stdout, "{answer}").and_then(|_| stdout.flush()).is_err() {
            break; // the other side went away
        }
    }
}

fn bench(args: &[String]) {
    let seconds: f64 = args.first().and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let mut threads: Vec<usize> = args.iter().skip(1).filter_map(|s| s.parse().ok()).collect();
    if threads.is_empty() {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        threads = vec![1, 2, 4, 8, 16, cores];
        threads.retain(|&t| t <= cores);
        threads.dedup();
    }
    println!("threads  iterations/s  speed-up");
    let mut single = None;
    for t in threads {
        let search = Search::new(Board::new(), SearchConfig::default(), None, None).unwrap();
        let start = Instant::now();
        search.run(t, Some(Duration::from_secs_f64(seconds)), None);
        let rate = search.iterations() as f64 / start.elapsed().as_secs_f64();
        let base = *single.get_or_insert(rate);
        println!("{t:7}  {rate:12.0}  {:8.2}", rate / base);
    }
}

fn tournament(args: &[String]) {
    use uttt_cli::tournament::{load_presets, run};
    let mut file = None;
    let (mut games, mut jobs) = (20u32, std::thread::available_parallelism().map_or(1, |n| n.get()));
    let (mut pairs_mode, mut only, mut min_score) = ("adjacent".to_string(), None::<Vec<String>>, 0.6f64);
    let (mut models, mut out) = ("data/models".to_string(), None::<String>);
    let mut against = None::<String>;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--games" => { games = value().parse().expect("--games N"); i += 1 }
            "--jobs" => { jobs = value().parse().expect("--jobs N"); i += 1 }
            "--pairs" => { pairs_mode = value(); i += 1 }
            "--only" => { only = Some(value().split(',').map(str::to_string).collect()); i += 1 }
            "--min-score" => { min_score = value().parse().expect("--min-score 0.6"); i += 1 }
            "--models" => { models = value(); i += 1 }
            "--out" => { out = Some(value()); i += 1 }
            "--against" => { against = Some(value()); i += 1 }
            f => file = Some(f.to_string()),
        }
        i += 1;
    }
    let file = file.expect("usage: uttt-cli tournament <presets.json> ...");
    let mut all = load_presets(std::path::Path::new(&file), std::path::Path::new(&models)).unwrap_or_else(|e| panic!("{e}"));
    if let Some(only) = &only {
        all.retain(|c| only.contains(&c.id));
    }
    if let Some(baseline) = against {
        return calibrate(&all, &baseline, games, jobs, out.as_deref());
    }
    // the list is weakest first; a pair is (stronger, weaker)
    let mut pairs = Vec::new();
    for (hi, stronger) in all.iter().enumerate() {
        for weaker in &all[..hi] {
            let adjacent = all[hi - 1].id == weaker.id;
            if pairs_mode == "all" || adjacent {
                pairs.push((stronger.clone(), weaker.clone()));
            }
        }
    }
    println!("{} pairs, {games} games each, {jobs} at a time", pairs.len());
    let start = Instant::now();
    let progress = |done: usize, total: usize| {
        if done.is_multiple_of(10) || done == total {
            eprintln!("  {done}/{total} games, {:.0} s", start.elapsed().as_secs_f64());
        }
    };
    let results = run(&pairs, games, jobs, &progress);
    println!("\n{:<20} {:>5} {:>6} {:>5} {:>7}", "stronger vs weaker", "wins", "losses", "draws", "score");
    let mut failed = 0;
    for r in &results {
        let ok = r.score() >= min_score;
        failed += usize::from(!ok);
        println!("{:<20} {:>5} {:>6} {:>5} {:>6.0}%{}", format!("{} vs {}", r.stronger, r.weaker), r.wins, r.losses, r.draws, 100.0 * r.score(), if ok { "" } else { "  <- not clearly stronger" });
    }
    if let Some(out) = out {
        let json = serde_json::json!({
            "games": games, "minScore": min_score, "seconds": start.elapsed().as_secs(),
            "note": "every search single-threaded with the preset's iteration budget; score = the stronger side's wins plus half its draws",
            "pairs": results.iter().map(|r| r.to_json()).collect::<Vec<_>>(),
        });
        std::fs::write(&out, serde_json::to_string_pretty(&json).unwrap() + "\n").expect("cannot write the results");
        println!("written to {out}");
    }
    if failed > 0 {
        eprintln!("{failed} pair(s) below {:.0}%", 100.0 * min_score);
        std::process::exit(1);
    }
}

/// every contender plays `baseline`; prints and writes each one's score (a calibration sweep, e.g. of stupidity)
fn calibrate(all: &[uttt_cli::tournament::Contender], baseline: &str, games: u32, jobs: usize, out: Option<&str>) {
    let base = all.iter().find(|c| c.id == baseline).unwrap_or_else(|| panic!("no preset {baseline}")).clone();
    let pairs: Vec<_> = all.iter().filter(|c| c.id != baseline).map(|c| (c.clone(), base.clone())).collect();
    println!("{} players against {baseline}, {games} games each, {jobs} at a time", pairs.len());
    let start = Instant::now();
    let results = uttt_cli::tournament::run(&pairs, games, jobs, &|done, total| {
        if done.is_multiple_of(40) || done == total {
            eprintln!("  {done}/{total} games, {:.0} s", start.elapsed().as_secs_f64());
        }
    });
    println!("\n{:<12} {:>10} {:>5} {:>6} {:>5} {:>7}", "player", "stupidity", "wins", "losses", "draws", "score");
    let mut points = Vec::new();
    for ((player, _), r) in pairs.iter().zip(&results) {
        println!("{:<12} {:>10} {:>5} {:>6} {:>5} {:>6.0}%", player.id, player.config.stupidity, r.wins, r.losses, r.draws, 100.0 * r.score());
        points.push(serde_json::json!({"id": player.id, "stupidity": player.config.stupidity, "iterations": player.iterations,
            "wins": r.wins, "losses": r.losses, "draws": r.draws, "score": r.score()}));
    }
    if let Some(out) = out {
        let json = serde_json::json!({"baseline": baseline, "baselineIterations": base.iterations, "games": games,
            "seconds": start.elapsed().as_secs(), "note": "score = the player's wins plus half its draws against the baseline; single-threaded seeded games",
            "points": points});
        std::fs::write(out, serde_json::to_string_pretty(&json).unwrap() + "\n").expect("cannot write the results");
        println!("written to {out}");
    }
}

/// one engine process speaking the protocol
struct EngineProcess {
    child: std::process::Child,
    input: std::process::ChildStdin,
    output: io::Lines<io::BufReader<std::process::ChildStdout>>,
}

impl EngineProcess {
    fn start(binary: &str) -> EngineProcess {
        let mut child = std::process::Command::new(binary)
            .arg("engine")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start {binary}: {e}"));
        let input = child.stdin.take().unwrap();
        let output = io::BufReader::new(child.stdout.take().unwrap()).lines();
        EngineProcess { child, input, output }
    }

    fn ask(&mut self, request: &serde_json::Value) -> serde_json::Value {
        writeln!(self.input, "{request}").and_then(|_| self.input.flush()).expect("engine input");
        let line = self.output.next().expect("the engine answered").expect("engine output");
        serde_json::from_str(&line).expect("the answer is JSON")
    }
}

impl Drop for EngineProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// two engine binaries play each other, each in its own process, colours alternating, games in parallel
fn versus(args: &[String]) {
    use uttt_core::{Move, Outcome, Player};
    let (mut a, mut b) = (None::<String>, None::<String>);
    let (mut games, mut threads) = (40u32, 1u64);
    let mut jobs = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (mut iterations, mut time_ms, mut policy) = (None::<u64>, None::<u64>, None::<String>);
    // settings for one side only, merged into its requests (e.g. a different budget, stupidity or network)
    let (mut a_extra, mut b_extra) = (serde_json::json!({}), serde_json::json!({}));
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--a" => a = Some(value()),
            "--b" => b = Some(value()),
            "--games" => games = value().parse().expect("--games N"),
            "--threads" => threads = value().parse().expect("--threads N"),
            "--jobs" => jobs = value().parse().expect("--jobs N"),
            "--iterations" => iterations = Some(value().parse().expect("--iterations N")),
            "--time-ms" => time_ms = Some(value().parse().expect("--time-ms N")),
            "--policy" => policy = Some(value()),
            "--a-extra" => a_extra = serde_json::from_str(&value()).expect("--a-extra takes a JSON object"),
            "--b-extra" => b_extra = serde_json::from_str(&value()).expect("--b-extra takes a JSON object"),
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    let (a, b) = (a.expect("--a BIN"), b.expect("--b BIN"));
    if iterations.is_none() && time_ms.is_none() {
        iterations = Some(20_000);
    }
    let budget = match (iterations, time_ms) {
        (Some(n), None) => format!("{n} iterations"),
        (None, Some(ms)) => format!("{ms} ms"),
        (Some(n), Some(ms)) => format!("{n} iterations or {ms} ms"),
        _ => unreachable!(),
    };
    println!("A = {a} {a_extra}\nB = {b} {b_extra}\n{games} games, {budget} a move, {threads} thread(s) each, {jobs} games at a time");
    let next = std::sync::atomic::AtomicU32::new(0);
    let results = std::sync::Mutex::new(Vec::<f64>::new()); // A's points per game
    let reused = std::sync::atomic::AtomicU64::new(0);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..jobs.max(1) {
            scope.spawn(|| {
                let (mut engine_a, mut engine_b) = (EngineProcess::start(&a), EngineProcess::start(&b));
                loop {
                    let game = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if game >= games {
                        break;
                    }
                    let a_plays_x = game.is_multiple_of(2);
                    let mut board = Board::new();
                    let mut moves: Vec<usize> = Vec::new();
                    while !board.is_over() {
                        let a_to_move = (board.to_move() == Player::One) == a_plays_x;
                        let mut request = serde_json::json!({"moves": moves, "threads": threads, "seed": u64::from(game) * 1000 + moves.len() as u64});
                        if let Some(n) = iterations {
                            request["iterations"] = n.into();
                        }
                        if let Some(ms) = time_ms {
                            request["timeMs"] = ms.into();
                        }
                        if let Some(p) = &policy {
                            request["policy"] = p.clone().into();
                        }
                        for (key, value) in (if a_to_move { &a_extra } else { &b_extra }).as_object().expect("a JSON object") {
                            request[key] = value.clone();
                        }
                        let answer = if a_to_move { engine_a.ask(&request) } else { engine_b.ask(&request) };
                        if answer["reused"] == true && a_to_move {
                            reused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let cell = answer["move"].as_u64().unwrap_or_else(|| panic!("no move: {answer}")) as usize;
                        board.try_play(Move::new(cell)).unwrap_or_else(|e| panic!("{} played an illegal move: {e}", if a_to_move { "A" } else { "B" }));
                        moves.push(cell);
                    }
                    let points = match board.outcome() {
                        Outcome::Win(p) if (p == Player::One) == a_plays_x => 1.0,
                        Outcome::Win(_) => 0.0,
                        _ => 0.5,
                    };
                    let mut r = results.lock().unwrap();
                    r.push(points);
                    if r.len().is_multiple_of(10) {
                        eprintln!("  {} games, {:.0} s", r.len(), start.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });
    let points = results.into_inner().unwrap();
    let n = points.len() as f64;
    let (wins, losses) = (points.iter().filter(|&&p| p == 1.0).count(), points.iter().filter(|&&p| p == 0.0).count());
    let draws = points.len() - wins - losses;
    let mean = points.iter().sum::<f64>() / n;
    let spread = (points.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    let margin = 1.96 * spread / n.sqrt();
    let verdict = if mean - margin > 0.5 {
        "A is stronger"
    } else if mean + margin < 0.5 {
        "A is weaker"
    } else {
        "no clear difference (rough check; more games for a close call)"
    };
    println!("\nA: {wins} wins, {losses} losses, {draws} draws: {:.0}% ± {:.0}% (95%) -> {verdict}", 100.0 * mean, 100.0 * margin);
    println!("A reused its tree on {} of its moves; {:.0} s", reused.into_inner(), start.elapsed().as_secs_f64());
}

fn selfplay(args: &[String]) {
    use uttt_cli::selfplay::{next_id, run, SelfPlay};
    let mut opts = SelfPlay {
        out: "data/selfplay/rust".into(),
        games: 100,
        first_id: 0,
        iterations: None,
        time: None,
        threads: 1,
        jobs: std::thread::available_parallelism().map_or(1, |n| n.get()),
        policy: None,
        sampled_plies: 8,
        max_time: None,
        seed: 0x5E1F,
        config: SearchConfig::default(),
    };
    let mut first_id = None;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--out" => opts.out = value().into(),
            "--games" => opts.games = value().parse().expect("--games N"),
            "--first-id" => first_id = Some(value().parse().expect("--first-id N")),
            "--iterations" => opts.iterations = Some(value().parse().expect("--iterations N")),
            "--time-ms" => opts.time = Some(Duration::from_millis(value().parse().expect("--time-ms N"))),
            "--threads" => opts.threads = value().parse().expect("--threads N"),
            "--jobs" => opts.jobs = value().parse().expect("--jobs N"),
            "--sampled-plies" => opts.sampled_plies = value().parse().expect("--sampled-plies N"),
            "--minutes" => opts.max_time = Some(Duration::from_secs_f64(value().parse::<f64>().expect("--minutes M") * 60.0)),
            "--seed" => opts.seed = value().parse().expect("--seed N"),
            "--policy" => {
                let path = value();
                let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
                opts.policy = Some(std::sync::Arc::new(uttt_nn::Network::read(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"))));
            }
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    if opts.iterations.is_none() && opts.time.is_none() {
        opts.iterations = Some(100_000);
    }
    opts.first_id = first_id.unwrap_or_else(|| next_id(&opts.out));
    // the seed depends on the first id, so a run that adds games to a directory does not repeat earlier games
    opts.seed ^= opts.first_id.wrapping_mul(0x2545_F491_4F6C_DD1D);
    println!(
        "self-play into {}: {} games from id {}, {} a move, {} thread(s) a game, {} games at a time, network: {}{}",
        opts.out.display(),
        opts.games,
        opts.first_id,
        match (opts.iterations, opts.time) {
            (Some(n), None) => format!("{n} iterations"),
            (_, Some(t)) => format!("{} ms", t.as_millis()),
            _ => unreachable!(),
        },
        opts.threads,
        opts.jobs,
        if opts.policy.is_some() { "yes" } else { "no (plain search)" },
        opts.max_time.map_or(String::new(), |t| format!(", stops starting games after {:.0} min", t.as_secs_f64() / 60.0)),
    );
    let every = (opts.games / 50).max(1);
    let summary = run(&opts, &|s, elapsed| {
        if s.games % every == 0 || s.games == opts.games {
            let per_game = elapsed.as_secs_f64() / f64::from(s.games);
            let left = f64::from(opts.games - s.games) * per_game;
            println!(
                "  {:>5}/{} games  {:>7} positions  X {} O {} draws {}  {:.0} s/game  elapsed {}  left at most {}",
                s.games, opts.games, s.positions, s.x_wins, s.o_wins, s.draws, per_game,
                clock(elapsed.as_secs_f64()),
                clock(opts.max_time.map_or(left, |t| left.min((t.as_secs_f64() - elapsed.as_secs_f64()).max(0.0) + per_game * opts.jobs as f64))),
            );
        }
    })
    .unwrap_or_else(|e| panic!("writing the games failed: {e}"));
    println!("done: {} games, {} positions (X {} O {} draws {})", summary.games, summary.positions, summary.x_wins, summary.o_wins, summary.draws);
}

/// seconds as h:mm:ss
fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}
