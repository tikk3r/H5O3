use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use clap::Parser;
use ndarray::{Array3, ArrayD, Axis, Ix3, Zip};

/// Score LOFAR calibration solutions and write validation_solutions.csv.
#[derive(Debug, Parser)]
struct Args {
    /// H5parm calibration solution files.
    #[arg(required = true, num_args = 1..)]
    h5parms: Vec<String>,
}

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = 2.0 * PI;

fn normalise_phase(value: f64) -> f64 {
    if value >= -PI && value < PI {
        value
    } else if value >= PI && value < 3.0 * PI {
        value - TAU
    } else if value >= -3.0 * PI && value < -PI {
        value + TAU
    } else {
        (value + PI).rem_euclid(TAU) - PI
    }
}

fn nanmean(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for value in values {
        if !value.is_nan() {
            sum += value;
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

fn circular_std(values: &[f64]) -> f64 {
    let mut sin_sum = 0.0;
    let mut cos_sum = 0.0;
    let mut count = 0usize;
    for &value in values {
        if !value.is_nan() {
            sin_sum += value.sin();
            cos_sum += value.cos();
            count += 1;
        }
    }
    if count == 0 {
        return f64::NAN;
    }
    let mut resultant = sin_sum.hypot(cos_sum) / count as f64;
    if resultant > 1.0 {
        resultant = 1.0;
    }
    (-2.0 * resultant.ln()).sqrt()
}

fn nanpercentile_90(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut values = values
        .into_iter()
        .filter(|value| !value.is_nan())
        .collect::<Vec<_>>();
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let position = (values.len() - 1) as f64 * 0.9;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        return values[lower];
    }
    values[lower] + (values[upper] - values[lower]) * (position - lower as f64)
}

fn solve_3x3(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<[f64; 3]> {
    for pivot in 0..3 {
        let row = (pivot..3)
            .max_by(|&a, &b| matrix[a][pivot].abs().total_cmp(&matrix[b][pivot].abs()))?;
        if matrix[row][pivot].abs() < 1e-24 {
            return None;
        }
        matrix.swap(pivot, row);
        rhs.swap(pivot, row);
        let divisor = matrix[pivot][pivot];
        for col in pivot..3 {
            matrix[pivot][col] /= divisor;
        }
        rhs[pivot] /= divisor;
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for col in pivot..3 {
                matrix[row][col] -= factor * matrix[pivot][col];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    Some(rhs)
}

fn parabola_cost(parameters: [f64; 3], phases: &[f64], x: &[f64]) -> f64 {
    phases
        .iter()
        .zip(x)
        .filter(|(phase, _)| !phase.is_nan())
        .map(|(&phase, &x)| {
            let residual = normalise_phase(
                phase - (parameters[0] * x * x + parameters[1] * x + parameters[2]),
            );
            residual * residual
        })
        .sum()
}

fn fit_wrapped_parabola(phases: &[f64], x: &[f64], initial: [f64; 3]) -> [f64; 3] {
    let mut parameters = initial;
    let mut cost = parabola_cost(parameters, phases, x);
    let mut damping = 1e-3;

    for _ in 0..100 {
        let mut normal = [[0.0; 3]; 3];
        let mut rhs = [0.0; 3];
        for (&phase, &x) in phases.iter().zip(x) {
            if phase.is_nan() {
                continue;
            }
            let features = [x * x, x, 1.0];
            let residual = normalise_phase(
                phase - (parameters[0] * features[0] + parameters[1] * features[1] + parameters[2]),
            );
            for row in 0..3 {
                rhs[row] += features[row] * residual;
                for col in 0..3 {
                    normal[row][col] += features[row] * features[col];
                }
            }
        }
        for (index, row) in normal.iter_mut().enumerate() {
            row[index] += damping * row[index].max(1.0);
        }
        let Some(delta) = solve_3x3(normal, rhs) else {
            break;
        };
        let candidate = [
            parameters[0] + delta[0],
            parameters[1] + delta[1],
            parameters[2] + delta[2],
        ];
        let candidate_cost = parabola_cost(candidate, phases, x);
        if candidate_cost < cost {
            parameters = candidate;
            let improvement = cost - candidate_cost;
            cost = candidate_cost;
            damping = (damping / 3.0).max(1e-12);
            if improvement <= 1e-12 * (1.0 + cost)
                || delta.iter().map(|value| value * value).sum::<f64>().sqrt() < 1e-10
            {
                break;
            }
        } else {
            damping *= 10.0;
            if damping > 1e12 {
                break;
            }
        }
    }
    parameters
}

fn subtract_parabola(phases: &[f64], multiplier: f64) -> Vec<f64> {
    let len = phases.len();
    let x = (0..len)
        .map(|index| index as f64 - (len as f64 / 2.0).ceil())
        .collect::<Vec<_>>();
    let valid_count = phases.iter().filter(|phase| !phase.is_nan()).count();
    if valid_count <= 5 {
        return phases.iter().map(|&phase| normalise_phase(phase)).collect();
    }

    let middle = len / 2;
    let centre_window = &phases[middle.saturating_sub(10)..(middle + 10).min(len)];
    let c = centre_window.iter().sum::<f64>() / centre_window.len() as f64;
    let scale = multiplier.max(1.0);
    let mut best_a = 0.0;
    let mut best_cost = f64::INFINITY;
    for index in 0..512 {
        let a = (-5e-4 + 1e-3 * index as f64 / 511.0) * scale;
        let cost = parabola_cost([a, 0.0, c], phases, &x);
        if cost < best_cost {
            best_a = a;
            best_cost = cost;
        }
    }
    let fitted = fit_wrapped_parabola(phases, &x, [best_a, 0.0, c]);
    phases
        .iter()
        .zip(x)
        .map(|(&phase, x)| normalise_phase(phase - (fitted[0] * x * x + fitted[1] * x + fitted[2])))
        .collect()
}

fn phase_wrap_count(phases: &Array3<f64>) -> f64 {
    let (antennas, frequencies, times) = phases.dim();
    let mut maximum: f64 = 0.0;
    for ant in 0..antennas {
        for time in 0..times {
            let mut sum = 0.0;
            for freq in 0..frequencies.saturating_sub(1) {
                let difference =
                    normalise_phase(phases[[ant, freq + 1, time]] - phases[[ant, freq, time]]);
                if !difference.is_nan() {
                    sum += difference / TAU;
                }
            }
            maximum = maximum.max(sum.abs());
        }
    }
    maximum
}

fn phase_noise_statistic(phases: &Array3<f64>, antenna: usize, wrap_count: f64) -> f64 {
    let (antennas, frequencies, times) = phases.dim();
    debug_assert!(antenna < antennas);
    let difference_count = frequencies.saturating_sub(1);
    let slice_size = difference_count / 10;
    let start = slice_size;
    let end = difference_count.saturating_sub(slice_size + 1).max(start);
    let mut delay_slope = vec![f64::NAN; times];
    for time in 0..times {
        delay_slope[time] = nanmean((start..end).map(|freq| {
            normalise_phase(phases[[antenna, freq, time]] - phases[[antenna, freq + 1, time]])
        }));
    }

    let x_offset = (frequencies as f64 / 2.0).ceil();
    let mut desloped = vec![vec![f64::NAN; times]; frequencies];
    for freq in 0..frequencies {
        let x = freq as f64 - x_offset;
        for time in 0..times {
            desloped[freq][time] =
                normalise_phase(phases[[antenna, freq, time]] + x * delay_slope[time]);
        }
    }
    for time in 0..times {
        let centre = nanmean((start..end).map(|freq| desloped[freq][time]));
        for row in &mut desloped {
            row[time] = normalise_phase(row[time] - centre);
        }
    }

    let mut detrended = vec![vec![f64::NAN; times]; frequencies];
    for time in 0..times {
        let column = (0..frequencies)
            .map(|freq| desloped[freq][time])
            .collect::<Vec<_>>();
        let fitted = subtract_parabola(&column, wrap_count);
        for freq in 0..frequencies {
            detrended[freq][time] = fitted[freq];
        }
    }
    for time in 0..times {
        let centre = nanmean((start..end).map(|freq| detrended[freq][time]));
        for row in &mut detrended {
            row[time] = normalise_phase(row[time] - centre);
        }
    }

    let noise = (0..times)
        .map(|time| {
            circular_std(
                &(0..frequencies)
                    .map(|freq| detrended[freq][time])
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    nanpercentile_90(noise) / PI * 180.0
}

fn remove_axis_zero(
    mut values: ArrayD<f64>,
    axes: &mut Vec<String>,
    axis_name: &str,
) -> Result<ArrayD<f64>> {
    if let Some(index) = axes.iter().position(|axis| axis == axis_name) {
        if values.shape()[index] == 0 {
            bail!("axis {axis_name} has no index 0");
        }
        values = values.index_axis(Axis(index), 0).to_owned();
        axes.remove(index);
    }
    Ok(values)
}

fn into_ant_freq_time(mut values: ArrayD<f64>, mut axes: Vec<String>) -> Result<Array3<f64>> {
    for axis in ["pol", "dir"] {
        values = remove_axis_zero(values, &mut axes, axis)?;
    }
    if axes.len() != 3
        || ["ant", "freq", "time"]
            .iter()
            .any(|axis| !axes.iter().any(|item| item == axis))
    {
        bail!("phase axes must contain ant, freq, and time; found {axes:?}");
    }
    let permutation =
        ["ant", "freq", "time"].map(|name| axes.iter().position(|axis| axis == name).unwrap());
    values
        .permuted_axes(permutation.to_vec())
        .into_dimensionality::<Ix3>()
        .context("phase data is not three-dimensional after selecting pol/dir")
}

fn phase_score(soltab: &h5o3::SolTab) -> Result<(f64, f64)> {
    let axes = soltab.get_axes();
    let mut values = soltab.get_values();
    let weights = soltab.get_weights();
    if values.shape() != weights.shape() {
        bail!("phase values and weights have different shapes");
    }
    Zip::from(&mut values)
        .and(&weights)
        .for_each(|value, &weight| {
            if weight > 0.0 {
                *value *= weight;
            } else {
                *value = f64::NAN;
            }
        });
    let phases = into_ant_freq_time(values, axes)?;
    if phases.dim().0 == 0 || phases.dim().1 == 0 {
        bail!("phase table has no antennas or frequencies");
    }

    let mut referenced = phases;
    for freq in 0..referenced.dim().1 {
        for time in 0..referenced.dim().2 {
            let reference = referenced[[0, freq, time]];
            for antenna in 0..referenced.dim().0 {
                referenced[[antenna, freq, time]] -= reference;
            }
        }
    }
    let wraps = phase_wrap_count(&referenced);
    let mut noise =
        (0..referenced.dim().0).map(|antenna| phase_noise_statistic(&referenced, antenna, wraps));
    let mut worst_noise = noise.next().unwrap_or(f64::NAN);
    for score in noise {
        if score > worst_noise {
            worst_noise = score;
        }
    }
    let score = 1.0 / (1.0 + ((worst_noise - 45.0) / 10.0).exp());
    Ok((score, wraps))
}

fn score_amplitudes(values: ArrayD<f64>, weights: ArrayD<f64>, axes: Vec<String>) -> Result<f64> {
    let mut value_axes = axes.clone();
    let mut weight_axes = axes;
    let values = remove_axis_zero(values, &mut value_axes, "pol")?;
    let weights = remove_axis_zero(weights, &mut weight_axes, "pol")?;
    if values.shape() != weights.shape() {
        bail!("amplitude values and weights have different shapes");
    }
    let selected = values
        .iter()
        .zip(weights.iter())
        .filter_map(|(&value, &weight)| (weight != 0.0).then_some(value))
        .collect::<Vec<_>>();
    let mean = selected.iter().sum::<f64>() / selected.len() as f64;
    let standard_deviation = (selected
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / selected.len() as f64)
        .sqrt();
    let outliers = selected
        .iter()
        .filter(|&&value| value > 1.5 || value < 0.67)
        .count();
    let offset_score = 1.0 - outliers as f64 / selected.len() as f64;
    Ok(offset_score * (1.0 - standard_deviation))
}

fn amplitude_score(soltab: &h5o3::SolTab) -> Result<f64> {
    score_amplitudes(soltab.get_values(), soltab.get_weights(), soltab.get_axes())
}

fn parse_source_id(input: &str) -> (String, bool) {
    let bytes = input.as_bytes();
    let prefix = b"ILTJ";
    for start in 0..bytes.len().saturating_sub(21) {
        if &bytes[start..start + 4] != prefix {
            continue;
        }
        let candidate = &bytes[start..start + 22];
        let digits =
            |range: std::ops::Range<usize>| candidate[range].iter().all(u8::is_ascii_digit);
        if digits(4..10)
            && candidate[10] == b'.'
            && digits(11..13)
            && matches!(candidate[13], b'+' | b'-')
            && digits(14..20)
            && candidate[20] == b'.'
            && digits(21..22)
        {
            return (String::from_utf8_lossy(candidate).into_owned(), true);
        }
    }
    let basename = Path::new(input)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    (basename, false)
}

fn csv_field(value: &str) -> String {
    if value
        .bytes()
        .any(|byte| matches!(byte, b',' | b'"' | b'\n' | b'\r'))
    {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn csv_number(value: Option<f64>) -> String {
    value
        .filter(|value| !value.is_nan())
        .map_or_else(String::new, |value| value.to_string())
}

fn accept_solutions(amplitude: Option<f64>, phase: f64) -> bool {
    !(amplitude.is_some_and(|score| score < 0.85) || phase < 0.5)
}

fn validate_file(path: &str) -> Result<(String, Option<f64>, f64, f64)> {
    let (source_id, parsed) = parse_source_id(path);
    if !parsed {
        eprintln!("WARNING: {path} does not contain a valid source ID (ILTJhhmmss.ss±ddmmss.s)");
    }
    let h5parm = h5o3::H5parm::open(&path.to_owned(), true)
        .map_err(|error| anyhow::anyhow!("failed to open H5parm {path}: {error}"))?;
    let solset = h5parm
        .get_solset("sol000".to_owned())
        .with_context(|| format!("{path} has no sol000 solset"))?;
    let phase_table = solset
        .get_soltab("phase000".to_owned())
        .with_context(|| format!("{path} has no sol000/phase000 table"))?;
    let (phase, wraps) = phase_score(phase_table)
        .with_context(|| format!("failed scoring phase table in {path}"))?;
    let amplitude = if solset.has_soltab("amplitude000") {
        Some(
            amplitude_score(solset.get_soltab("amplitude000".to_owned())?)
                .with_context(|| format!("failed scoring amplitude table in {path}"))?,
        )
    } else {
        None
    };
    Ok((source_id, amplitude, phase, wraps))
}

fn run() -> Result<()> {
    let args = Args::parse();
    let output = File::create("validation_solutions.csv")
        .context("failed to create validation_solutions.csv")?;
    let mut writer = BufWriter::new(output);
    writeln!(
        writer,
        "source_id,amp_score,phase_score,wrap_count,comment,accept_solutions"
    )?;

    for path in &args.h5parms {
        let (source_id, amplitude, phase, wraps) = validate_file(path)?;
        let accepted = accept_solutions(amplitude, phase);
        println!(
            "{{'source_id': {:?}, 'amp_score': {}, 'phase_score': {}, 'wrap_count': {}}}",
            source_id,
            amplitude.map_or_else(|| "None".to_owned(), |score| score.to_string()),
            phase,
            wraps
        );
        writeln!(
            writer,
            "{},{},{},{},{},{}",
            csv_field(&source_id),
            csv_number(amplitude),
            csv_number(Some(phase)),
            csv_number(Some(wraps)),
            "",
            if accepted { "True" } else { "False" }
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, IxDyn};

    #[test]
    fn source_id_matches_or_uses_basename() {
        assert_eq!(
            parse_source_id("/data/ILTJ123456.78-123456.7_solutions.h5"),
            ("ILTJ123456.78-123456.7".to_owned(), true)
        );
        assert_eq!(
            parse_source_id("/data/other.h5"),
            ("other.h5".to_owned(), false)
        );
    }

    #[test]
    fn phase_wrap_count_and_acceptance_thresholds() {
        let phases = array![[[0.0], [0.5], [1.0]], [[0.0], [PI], [0.0]]];
        assert!((phase_wrap_count(&phases) - 1.0).abs() < 1e-12);
        assert!(!accept_solutions(Some(0.84), 0.8));
        assert!(accept_solutions(Some(f64::NAN), 0.8));
        assert!(accept_solutions(None, f64::NAN));
        assert!(!accept_solutions(None, 0.49));
    }

    #[test]
    fn normalise_fast_path_matches_euclidean_remainder() {
        let reference = |value: f64| (value + PI).rem_euclid(TAU) - PI;
        let mut values = vec![
            -3.0 * PI,
            -PI,
            -0.0,
            0.0,
            PI,
            3.0 * PI,
            -100.0 * TAU,
            100.0 * TAU,
            -1e100,
            1e100,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ];
        values.extend((0..=6000).map(|index| -3.0 * PI + 6.0 * PI * index as f64 / 6000.0));

        for value in values {
            let actual = normalise_phase(value);
            let expected = reference(value);
            if expected.is_nan() {
                assert!(actual.is_nan(), "value={value}");
            } else {
                assert!(
                    (actual - expected).abs() <= 2e-15,
                    "value={value}, actual={actual}, expected={expected}"
                );
                assert!(
                    (-PI..PI).contains(&actual),
                    "value={value}, actual={actual}"
                );
            }
        }
    }

    #[test]
    fn circular_std_omits_nan_but_propagates_infinity() {
        assert!(circular_std(&[0.0, f64::NAN]).abs() < 1e-12);
        assert!(circular_std(&[f64::INFINITY]).is_nan());
    }

    #[test]
    fn wrapped_parabola_fit_removes_known_curve() {
        let phases = (0..12)
            .map(|index| {
                let x = index as f64 - 6.0;
                normalise_phase(0.0002 * x * x + 0.03 * x + 0.4)
            })
            .collect::<Vec<_>>();
        let residual = subtract_parabola(&phases, 1.0);
        let spread = nanpercentile_90(residual);
        assert!(spread.abs() < 1e-6);
    }

    #[test]
    fn phase_axes_are_selected_and_reordered_by_name() {
        let values =
            ArrayD::from_shape_vec(IxDyn(&[2, 1, 1, 2]), vec![10.0, 99.0, 20.0, 99.0]).unwrap();
        let result = into_ant_freq_time(
            values,
            vec!["freq".into(), "ant".into(), "time".into(), "pol".into()],
        )
        .unwrap();
        assert_eq!(result.shape(), &[1, 2, 1]);
        assert_eq!(result[[0, 0, 0]], 10.0);
        assert_eq!(result[[0, 1, 0]], 20.0);
    }

    #[test]
    fn amplitude_score_uses_first_polarisation_and_nonzero_weights() {
        let values = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 10.0, 20.0]).unwrap();
        let weights = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let score = score_amplitudes(values, weights, vec!["pol".into(), "time".into()]).unwrap();
        assert!((score - 0.25).abs() < 1e-12);
    }

    #[test]
    fn csv_quotes_commas_and_doubles_quotes() {
        assert_eq!(csv_field("source,\"one\""), "\"source,\"\"one\"\"\"");
    }
}
