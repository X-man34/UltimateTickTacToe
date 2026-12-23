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
        _ => {
            eprintln!("usage: uttt-cli engine              JSON-lines engine protocol on stdin/stdout");
            eprintln!("       uttt-cli bench [s] [threads...] iterations per second from the empty board");
            eprintln!("       uttt-cli tournament <presets.json> [--games N] [--jobs N] [--pairs adjacent|all] [--only id,id]");
            eprintln!("                  [--min-score S] [--models dir] [--out results.json]   checks that each opponent beats the one before it");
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
            f => file = Some(f.to_string()),
        }
        i += 1;
    }
    let file = file.expect("usage: uttt-cli tournament <presets.json> ...");
    let mut all = load_presets(std::path::Path::new(&file), std::path::Path::new(&models)).unwrap_or_else(|e| panic!("{e}"));
    if let Some(only) = &only {
        all.retain(|c| only.contains(&c.id));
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
        if done % 10 == 0 || done == total {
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
