//! `feather` — the Feather CLI.
//!
//! Every command opens the `.feather` file, does one thing and saves. The file
//! is the database: there is no server and no daemon. Vectors are read from
//! `.npy` files (NumPy's own format) so the embeddings you already have on disk
//! go in without a conversion step.
//!
//! Run `feather` with no arguments for the splash and the command list, or
//! `feather up` for the animated one.

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use feather_db_cli::{splash, DB};
use ndarray::Array1;

#[derive(Parser)]
#[command(
    name = "feather",
    version = env!("CARGO_PKG_VERSION"),
    about = "Feather — embedded vector database + living context engine",
    long_about = "Feather — embedded vector database + living context engine.\n\n\
                  A `.feather` file IS the database: no server, no daemon. The richer \
                  context-engine surface (namespaces, attributes, hybrid retrieval, \
                  context_chain, agent memory) is Python-only for now — `pip install feather-db`.",
    after_help = "Vectors are read from .npy files, e.g.\n  \
                  python -c \"import numpy as np; np.save('q.npy', np.random.rand(128).astype('float32'))\"\n\n\
                  Docs: https://github.com/feather-store/feather"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Create an empty database file of a given vector dimension.
    New {
        /// Where to create the .feather file
        path: PathBuf,
        /// Vector dimension of the default ("text") modality
        #[arg(long)]
        dim: usize,
    },

    /// Add one vector, with optional metadata, and save.
    Add {
        /// The .feather file
        db: PathBuf,
        /// Record id — unique per database; adding an existing id replaces it
        id: u64,
        /// .npy file holding one float32 vector (its length sets the dimension)
        #[arg(short, long)]
        npy: PathBuf,
        /// Unix seconds this record was created (default: now)
        #[arg(long)]
        timestamp: Option<i64>,
        /// Relevance weight, 0.0–1.0; multiplies into the decay score
        #[arg(long, default_value_t = 1.0)]
        importance: f32,
        /// 0 fact · 1 preference · 2 event · 3 conversation
        #[arg(long, default_value_t = 0)]
        context_type: u8,
        /// Where this record came from, e.g. a model name or "user"
        #[arg(long)]
        source: Option<String>,
        /// Human-readable text; also what keyword search indexes
        #[arg(long)]
        content: Option<String>,
        /// Which modality index to store the vector in
        #[arg(long, default_value = "text")]
        modality: String,
    },

    /// Draw a graph edge from one record to another, and save.
    Link {
        /// The .feather file
        db: PathBuf,
        /// Source record id
        from: u64,
        /// Target record id
        to: u64,
    },

    /// Erase records so nothing of them remains: the file is rewritten, the
    /// WAL rotated away, and records derived from or citing them go too.
    /// Prints the receipt (JSON); exits non-zero if it is not verified.
    ///
    /// This is the GDPR path. `forget` only blanks a record; erase removes the
    /// bytes, the vector and the graph node. It also ends time travel: every
    /// kept history file is deleted, because erased data may live only there.
    Erase {
        /// The .feather file
        db: PathBuf,
        /// namespace_id to erase
        #[arg(long)]
        namespace: Option<String>,
        /// with --namespace: its dotted children too (a.b -> a.b.c)
        #[arg(long)]
        prefix: bool,
        /// entity_id to erase (with --namespace: only within it)
        #[arg(long)]
        entity: Option<String>,
        /// a record id to erase (repeatable)
        #[arg(long = "id")]
        ids: Vec<u64>,
        /// plan only: print what would be erased, change nothing
        #[arg(long)]
        dry_run: bool,
    },

    /// Nearest neighbours of a query vector. Prints "ID: <id>  Score: <dist>",
    /// nearest first; Score is the L2 distance, so smaller is closer.
    Search {
        /// The .feather file
        db: PathBuf,
        /// .npy file holding the float32 query vector
        #[arg(short, long)]
        npy: PathBuf,
        /// How many neighbours to return
        #[arg(long, default_value_t = 5)]
        k: usize,
        /// Keep only this context type (0 fact · 1 preference · 2 event · 3 conversation)
        #[arg(long)]
        type_filter: Option<u8>,
        /// Keep only records with this exact source
        #[arg(long)]
        source_filter: Option<String>,
        /// Which modality index to search
        #[arg(long, default_value = "text")]
        modality: String,
    },

    /// The splash: the wordmark over the Goa surf, animated. Needs no database.
    ///
    /// Piped or redirected it prints one plain frame instead of animating, so
    /// `feather up > shot.txt` stays readable. Honours NO_COLOR.
    Up {
        /// tide · sundown · noel · horizon
        #[arg(long, default_value = "tide")]
        theme: String,
        /// One frame, no animation — for a screenshot
        #[arg(long = "static")]
        statik: bool,
        /// How long to run before leaving the final frame up
        #[arg(long, default_value_t = 7.0)]
        seconds: f64,
        /// Frames per second
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        /// Draw without ANSI colour
        #[arg(long)]
        no_color: bool,
        /// Width to draw at, 72-110 (default: $COLUMNS, else 92)
        #[arg(long)]
        cols: Option<i32>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let Some(command) = cli.command else {
        // Bare `feather`: the still splash and the command list. Printing
        // usage to stderr and exiting 2 is a poor first thing to show
        // someone who just ran `cargo install feather-db-cli`.
        return splash::banner().map_err(|e| anyhow::anyhow!(e));
    };
    match command {
        Commands::New { path, dim } => {
            DB::try_open(&path, dim).map_err(|e| anyhow::anyhow!("Failed to create DB: {e}"))?;
            println!("Created: {:?}", path);
        }
        Commands::Add { db, id, npy, timestamp, importance, context_type, source, content, modality } => {
            let arr: Array1<f32> = ndarray_npy::read_npy(&npy)?;
            let dim = arr.len();
            let db = DB::try_open(&db, dim).map_err(|e| anyhow::anyhow!("Open failed: {e}"))?;
            
            let ts = timestamp.unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs() as i64
            });

            db.try_add_with_meta(
                id, arr.as_slice().unwrap(), 
                ts, importance, context_type, 
                source.as_deref(), content.as_deref(), Some(&modality)
            ).map_err(|e| anyhow::anyhow!("Add failed: {e}"))?;
            db.try_save().map_err(|e| anyhow::anyhow!("Save failed: {e}"))?;
            println!("Added ID {} to modality '{}'", id, modality);
        }
        Commands::Link { db, from, to } => {
            let db = DB::try_open(&db, 0).map_err(|e| anyhow::anyhow!("Open failed: {e}"))?;
            db.try_link(from, to).map_err(|e| anyhow::anyhow!("Link failed: {e}"))?;
            db.try_save().map_err(|e| anyhow::anyhow!("Save failed: {e}"))?;
            println!("Linked {} -> {}", from, to);
        }
        Commands::Erase { db, namespace, prefix, entity, ids, dry_run } => {
            let db = DB::try_open(&db, 0).map_err(|e| anyhow::anyhow!("Open failed: {e}"))?;
            let receipt = db.try_erase(namespace.as_deref(), prefix, entity.as_deref(), &ids, dry_run)
                .map_err(|e| anyhow::anyhow!("Erase failed: {e}"))?;
            println!("{receipt}");
            if !dry_run && !receipt.contains("\"verified\":true") {
                anyhow::bail!("the erasure is not verified; see \"problems\" in the receipt");
            }
        }
        Commands::Search { db, npy, k, type_filter, source_filter, modality } => {
            let arr: Array1<f32> = ndarray_npy::read_npy(&npy)?;
            let dim = arr.len();
            let db = DB::try_open(&db, dim).map_err(|e| anyhow::anyhow!("Open failed: {e}"))?;
            
            let (ids, dists) = if type_filter.is_some() || source_filter.is_some() {
                db.try_search_with_filter(arr.as_slice().unwrap(), k, type_filter, source_filter.as_deref(), Some(&modality))
            } else {
                db.try_search(arr.as_slice().unwrap(), k, Some(&modality))
            }.map_err(|e| anyhow::anyhow!("Search failed: {e}"))?;

            for (id, dist) in ids.iter().zip(dists.iter()) {
                if *id != 0 || *dist != 0.0 {
                    println!("ID: {}  Score: {:.4}", id, dist);
                }
            }
        }
        Commands::Up { theme, statik, seconds, fps, no_color, cols } => {
            splash::run(&theme, statik, seconds, fps, no_color, cols)
                .map_err(|e| anyhow::anyhow!(e))?;
        }
    }
    Ok(())
}
