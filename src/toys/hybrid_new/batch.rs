//! Scripts for `HybridNew` toys on a batch system (`G2.09`).

use std::path::Path;

use super::HybridRule;
use crate::toys::test_stats::TestStatKind;
use crate::toys::ToyMode;

/// Cluster batch scheduler backend for distributed multi-thousand-toy `HybridNew` campaigns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchBackend {
    /// HTCondor (e.g. CERN LXPLUS / CMS Tier-3).
    Condor,
    /// Slurm HPC array jobs.
    Slurm,
}

impl BatchBackend {
    /// Canonical lowercase name (`"condor"` or `"slurm"`).
    pub fn as_str(self) -> &'static str {
        match self {
            BatchBackend::Condor => "condor",
            BatchBackend::Slurm => "slurm",
        }
    }

    /// Parse a batch backend string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "condor" | "htcondor" => Ok(BatchBackend::Condor),
            "slurm" | "sbatch" => Ok(BatchBackend::Slurm),
            _ => Err(format!(
                "unknown batch backend '{s}': expected 'condor' or 'slurm'"
            )),
        }
    }
}

/// Configuration for [`generate_batch_script`].
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Path to datacard file passed to each worker job.
    pub datacard: String,
    /// Logical campaign / job name (used for filenames and scheduler job name).
    pub job_name: String,
    /// Directory where per-job grid JSON files and logs are written.
    pub output_dir: String,
    /// Grid of signal-strength values `r` to scan.
    pub r_values: Vec<f64>,
    /// Number of S+B toys per worker job.
    pub toys_per_job: usize,
    /// Independent jobs (with distinct seeds) per `r` grid point.
    pub jobs_per_point: usize,
    /// Starting RNG seed; task `k` receives `base_seed + k`.
    pub base_seed: u64,
    /// Test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub test_stat: TestStatKind,
    /// Toy generation mode (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Exclusion rule (`Cls` or `Pmu`).
    pub rule: HybridRule,
    /// Confidence level (e.g. `0.95`).
    pub cl: f64,
    /// `RAYON_NUM_THREADS` / CPU cores requested per job.
    pub threads_per_job: usize,
    /// Executable name or path (defaults to `"hep-combine"`).
    pub binary: String,
    /// Optional HTCondor `+JobFlavour` (e.g. `"workday"`) or Slurm `--time` (e.g. `"02:00:00"`).
    pub walltime: Option<String>,
    /// Optional Slurm `--partition` (ignored by Condor).
    pub partition: Option<String>,
    /// Optional memory request in MB (defaults to `2000`).
    pub memory_mb: Option<usize>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            datacard: "datacard.txt".into(),
            job_name: "hybrid_grid".into(),
            output_dir: "hybrid_grids".into(),
            r_values: vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0],
            toys_per_job: 1000,
            jobs_per_point: 5,
            base_seed: 100001,
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            threads_per_job: 4,
            binary: "hep-combine".into(),
            walltime: None,
            partition: None,
            memory_mb: Some(2000),
        }
    }
}

/// Generated cluster submission bundle (scheduler submit file + worker script + task manifest +
/// race-free merge command).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchBundle {
    pub backend: BatchBackend,
    pub submit_filename: String,
    pub submit_script: String,
    pub worker_filename: String,
    pub worker_script: String,
    pub manifest_filename: String,
    pub manifest: String,
    pub merge_command: String,
    pub total_jobs: usize,
}

impl BatchBundle {
    /// Write submit file, worker script (executable `0o755` on Unix), task manifest, and the
    /// scheduler's `logs/` directory into `dir` so jobs can be submitted immediately (`REV-UX-01`).
    pub fn write_to_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| {
            format!(
                "BatchBundle::write_to_dir: cannot create {}: {e}",
                dir.display()
            )
        })?;
        let write = |name: &str, text: &str| {
            std::fs::write(dir.join(name), text).map_err(|e| format!("cannot write {name}: {e}"))
        };
        write(&self.submit_filename, &self.submit_script)?;
        write(&self.worker_filename, &self.worker_script)?;
        write(&self.manifest_filename, &self.manifest)?;

        // The schedulers do not create the folder of the output files.
        let log_dirs: Vec<&Path> = (self.submit_script.lines())
            .filter_map(output_file)
            .filter_map(|file| Path::new(file).parent())
            .filter(|parent| !parent.as_os_str().is_empty() && parent.is_relative())
            .collect();
        for log_dir in &log_dirs {
            std::fs::create_dir_all(dir.join(log_dir))
                .map_err(|e| format!("cannot create log directory {}: {e}", log_dir.display()))?;
        }
        if log_dirs.is_empty() {
            std::fs::create_dir_all(dir.join("logs"))
                .map_err(|e| format!("cannot create logs directory: {e}"))?;
        }

        make_executable(dir, &self.worker_filename)?;
        if self.backend == BatchBackend::Slurm {
            make_executable(dir, &self.submit_filename)?;
        }
        Ok(())
    }
}

/// The file that a line of a submit file sends the output of a job to.
fn output_file(line: &str) -> Option<&str> {
    let line = line.trim();
    let condor = || line.strip_prefix("output")?.trim_start().strip_prefix('=');
    line.strip_prefix("#SBATCH --output=")
        .or_else(condor)
        .map(str::trim)
}

#[cfg(unix)]
fn make_executable(dir: &Path, name: &str) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    let mut permissions = std::fs::metadata(&path)
        .map_err(|e| format!("cannot stat {name}: {e}"))?
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&path, permissions).map_err(|e| format!("cannot chmod {name}: {e}"))
}

#[cfg(not(unix))]
fn make_executable(_dir: &Path, _name: &str) -> Result<(), String> {
    Ok(())
}

/// Generate a race-free HTCondor or Slurm batch campaign bundle (`G2.09`) for distributed
/// `HybridNew` toy-grid production.
pub fn generate_batch_script(
    backend: BatchBackend,
    cfg: &BatchConfig,
) -> Result<BatchBundle, String> {
    let invalid = |what: &str| Err(format!("generate_batch_script: {what}"));
    if cfg.r_values.is_empty() {
        return invalid("r_values must not be empty");
    }
    if cfg.r_values.iter().any(|r| !r.is_finite()) {
        return invalid("all r_values must be finite");
    }
    if cfg.toys_per_job == 0 {
        return invalid("toys_per_job must be >= 1");
    }
    if cfg.jobs_per_point == 0 {
        return invalid("jobs_per_point must be >= 1");
    }
    if cfg.threads_per_job == 0 {
        return invalid("threads_per_job must be >= 1");
    }
    if !(cfg.cl > 0.0 && cfg.cl < 1.0) {
        return invalid(&format!("cl must be in (0, 1), got {}", cfg.cl));
    }

    let name = sanitize_job_name(&cfg.job_name);
    let out = cfg.output_dir.trim_end_matches('/');
    let total_jobs = cfg.r_values.len() * cfg.jobs_per_point;
    let mut manifest = String::new();
    for task in 0..total_jobs {
        let (point, job) = (task / cfg.jobs_per_point, task % cfg.jobs_per_point);
        let seed = cfg.base_seed.wrapping_add(task as u64);
        let r = signal_strength_text(cfg.r_values[point]);
        manifest += &format!("{r} {seed} {out}/{name}_r{point:03}_j{job:03}_s{seed}.json\n");
    }

    let worker = format!("run_{name}.sh");
    let tasks = format!("{name}_tasks.txt");
    let toy_flag = match cfg.toy_mode {
        ToyMode::Frequentist => "--toysFrequentist",
        ToyMode::PriorPredictive => "--toysPriorPredictive",
        ToyMode::NoSystematics => "--toysNoSystematics",
    };
    let worker_script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         R_VAL=\"$1\"\n\
         SEED=\"$2\"\n\
         GRID_OUT=\"$3\"\n\
         mkdir -p \"$(dirname \"$GRID_OUT\")\"\n\
         export RAYON_NUM_THREADS={threads}\n\
         \"{bin}\" combine -M HybridNew \"{card}\" \\\n\
           --singlePoint \"$R_VAL\" \\\n\
           --testStat {ts} \\\n\
           --rule {rule} \\\n\
           --cl {cl} \\\n\
           -T {toys} \\\n\
           -s \"$SEED\" \\\n\
           {toy_flag} \\\n\
           --saveGrid \"$GRID_OUT\"\n",
        threads = cfg.threads_per_job,
        bin = cfg.binary,
        card = cfg.datacard,
        ts = cfg.test_stat.as_str(),
        rule = cfg.rule.as_str(),
        cl = cfg.cl,
        toys = cfg.toys_per_job,
    );

    // TOY-03: emit a real working CLI merge command (`hybrid-limits --from-grid ... --grid-out ...`)
    // that expands per-job JSON grids into a comma-separated list, merges them, computes the limit,
    // and writes the merged grid file.
    let merge_command = format!(
        "\"{bin}\" hybrid-limits --from-grid \"$(printf '%s,' \"{out}/{name}\"_r*.json | sed 's/,$//')\" --grid-out \"{out}/{name}_merged.json\" --cl {cl} --rule {rule}",
        bin = cfg.binary,
        cl = cfg.cl,
        rule = cfg.rule.as_str(),
    );

    let cpus = cfg.threads_per_job;
    let mem = cfg.memory_mb.unwrap_or(2000);
    let (submit_filename, submit_script) = match backend {
        BatchBackend::Condor => {
            let flavour = cfg.walltime.as_deref().unwrap_or("workday");
            let script = format!(
                "# Auto-generated HTCondor submission file for hep-combine HybridNew ({total_jobs} jobs)\n\
                 # Prerequisite (before condor_submit): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 universe                = vanilla\n\
                 executable              = {worker}\n\
                 arguments               = $(R_VAL) $(SEED) $(GRID_OUT)\n\
                 output                  = {out}/logs/{name}_$(ClusterId)_$(ProcId).out\n\
                 error                   = {out}/logs/{name}_$(ClusterId)_$(ProcId).err\n\
                 log                     = {out}/logs/{name}_$(ClusterId).log\n\
                 request_cpus            = {cpus}\n\
                 request_memory          = {mem}MB\n\
                 +JobFlavour             = \"{flavour}\"\n\
                 should_transfer_files   = YES\n\
                 when_to_transfer_output = ON_EXIT\n\
                 queue R_VAL,SEED,GRID_OUT from {tasks}\n"
            );
            (format!("{name}.sub"), script)
        }
        BatchBackend::Slurm => {
            let time = cfg.walltime.as_deref().unwrap_or("02:00:00");
            let partition = (cfg.partition.as_deref())
                .map(|p| format!("#SBATCH --partition={p}\n"))
                .unwrap_or_default();
            let last = total_jobs - 1;
            let script = format!(
                "#!/usr/bin/env bash\n\
                 #SBATCH --job-name={name}\n\
                 #SBATCH --array=0-{last}\n\
                 #SBATCH --cpus-per-task={cpus}\n\
                 #SBATCH --mem={mem}M\n\
                 #SBATCH --time={time}\n\
                 {partition}\
                 #SBATCH --output={out}/logs/{name}_%A_%a.out\n\
                 #SBATCH --error={out}/logs/{name}_%A_%a.err\n\
                 # Prerequisite (run BEFORE sbatch so Slurm can open log files): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 set -euo pipefail\n\
                 LINE=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" \"{tasks}\")\n\
                 read -r R_VAL SEED GRID_OUT <<< \"$LINE\"\n\
                 bash \"{worker}\" \"$R_VAL\" \"$SEED\" \"$GRID_OUT\"\n"
            );
            (format!("{name}.sbatch"), script)
        }
    };
    Ok(BatchBundle {
        backend,
        submit_filename,
        submit_script,
        worker_filename: worker,
        worker_script,
        manifest_filename: tasks,
        manifest,
        merge_command,
        total_jobs,
    })
}

/// `r` with 8 decimals, or with all its digits if it is so small that these are not enough: a job of a small `r` must
/// not test 0 instead.
fn signal_strength_text(r: f64) -> String {
    let text = format!("{r:.8}");
    let is_close = |shown: f64| (shown - r).abs() <= 1e-6 * r.abs();
    if text.parse().is_ok_and(is_close) {
        text
    } else {
        r.to_string()
    }
}

fn sanitize_job_name(raw: &str) -> String {
    if raw.is_empty() {
        return "hybrid_grid".into();
    }
    let is_safe = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    raw.chars()
        .map(|c| if is_safe(c) { c } else { '_' })
        .collect()
}
