//! Frontend metrics owned by a generation, never by an OpenAI renderer.
//! Python-compatible series have no rank label: the node scrape sums ranks.
use crate::message::{
    config::{DisaggregationMode, ServerArgs},
    finish_reason::{FinishKind, FinishReason},
    request::GenerateRequest,
    response::ChunkEvent,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fmt::Write,
    sync::{Arc, Mutex},
    time::Instant,
};

type Labels = BTreeMap<String, String>;
const TOKENS: &[f64] = &[
    100., 300., 500., 700., 1000., 1500., 2000., 3000., 4000., 5000., 6000., 7000., 8000., 9000.,
    10000., 12500., 15000., 17500., 20000., 22500., 25000., 27500., 30000., 35000., 40000., 60000.,
    80000., 100000., 200000., 300000., 400000., 600000., 800000., 1000000., 1100000.,
];
const TTFT: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1., 2., 4., 6., 8., 10., 20., 40., 60., 80., 100., 200., 400.,
];
const E2E: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1., 2., 4., 6., 8., 10., 20., 40., 60., 80., 100., 200., 400., 600.,
    1200., 1800., 2400.,
];
const ITL: &[f64] = &[
    0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080,
    0.100, 0.200, 0.400, 0.600, 0.800, 1., 2., 4., 6., 8.,
];

#[derive(Clone, Debug)]
enum Sample {
    Counter(f64),
    Gauge(f64),
    Histogram {
        bounds: Vec<f64>,
        counts: Vec<u64>,
        sum: f64,
        count: u64,
    },
}

#[derive(Debug, Default)]
pub(crate) struct Metrics {
    enabled: bool,
    labels: Labels,
    http_labels: Labels,
    custom_labels: Vec<String>,
    priority: bool,
    default_priority: Option<i64>,
    prefill: bool,
    buckets: BTreeMap<&'static str, Vec<f64>>,
    samples: Mutex<BTreeMap<(&'static str, Labels), Sample>>,
    routing_keys: Mutex<BTreeMap<String, usize>>,
}

impl Metrics {
    pub(crate) fn from_args(args: &ServerArgs) -> Arc<Self> {
        let config = &args.launch_server_info.0;
        let mut labels = Labels::from([
            ("model_name".into(), args.served_model_name.clone()),
            (
                "engine_type".into(),
                match args.disaggregation_mode {
                    DisaggregationMode::Prefill => "prefill",
                    DisaggregationMode::Decode => "decode",
                    _ => "unified",
                }
                .into(),
            ),
        ]);
        let priority = config.get("enable_priority_scheduling") == Some(&Value::Bool(true));
        if priority {
            labels.insert("priority".into(), String::new());
        }
        let custom_labels: Vec<String> = config
            .get("tokenizer_metrics_allowed_custom_labels")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        for key in &custom_labels {
            labels.insert(key.clone(), String::new());
        }
        let http_labels: Labels = config
            .get("extra_metric_labels")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned())))
            .collect();
        labels.extend(http_labels.clone());
        let buckets = [
            (
                "time_to_first_token_seconds",
                "bucket_time_to_first_token",
                TTFT,
                false,
            ),
            (
                "inter_token_latency_seconds",
                "bucket_inter_token_latency",
                ITL,
                false,
            ),
            (
                "request_time_per_output_token_seconds",
                "bucket_inter_token_latency",
                ITL,
                false,
            ),
            (
                "e2e_request_latency_seconds",
                "bucket_e2e_request_latency",
                E2E,
                false,
            ),
            (
                "prompt_tokens_histogram",
                "prompt_tokens_buckets",
                TOKENS,
                true,
            ),
            (
                "uncached_prompt_tokens_histogram",
                "prompt_tokens_buckets",
                TOKENS,
                true,
            ),
            (
                "generation_tokens_histogram",
                "generation_tokens_buckets",
                TOKENS,
                true,
            ),
            (
                "outbound_latency_seconds",
                "",
                &[
                    0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.500, 1., 2., 5., 10.,
                    20., 40., 60.,
                ][..],
                false,
            ),
            (
                "get_loads_duration_seconds",
                "",
                &[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.][..],
                false,
            ),
        ]
        .into_iter()
        .map(|(name, key, default, rule)| (name, resolve_buckets(config.get(key), default, rule)))
        .collect();
        let metrics = Arc::new(Self {
            enabled: args.metrics.is_some(),
            labels,
            http_labels,
            custom_labels,
            priority,
            default_priority: args.default_priority_value,
            prefill: args.disaggregation_mode == DisaggregationMode::Prefill,
            buckets,
            ..Default::default()
        });
        metrics.add("routing_keys_active", &Labels::new(), 0., true);
        metrics
    }

    pub(crate) fn request(self: &Arc<Self>) -> Option<RequestMetrics> {
        self.enabled.then(|| RequestMetrics {
            metrics: self.clone(),
            labels: self.labels.clone(),
            created: Instant::now(),
            first: None,
            last: None,
            tokens: 0,
            stream: false,
            grammar: false,
            finished: false,
        })
    }

    pub(crate) fn custom_labels(&self, raw: Option<&Value>) -> Result<Labels, String> {
        let Some(raw) = raw.filter(|v| !v.is_null()) else {
            return Ok(Labels::new());
        };
        let object = raw.as_object().ok_or("custom_labels must be an object")?;
        object
            .iter()
            .map(|(k, v)| {
                if !self.custom_labels.contains(k) {
                    return Err(format!("custom metric label {k} is not allowed"));
                }
                Ok((
                    k.clone(),
                    v.as_str()
                        .ok_or("custom label values must be strings")?
                        .to_owned(),
                ))
            })
            .collect()
    }

    fn add(&self, name: &'static str, labels: &Labels, value: f64, gauge: bool) {
        if !self.enabled {
            return;
        }
        let mut samples = self.samples.lock().unwrap();
        let sample = samples.entry((name, labels.clone())).or_insert(if gauge {
            Sample::Gauge(0.)
        } else {
            Sample::Counter(0.)
        });
        match sample {
            Sample::Counter(v) | Sample::Gauge(v) => *v += value,
            _ => unreachable!(),
        }
    }

    fn histogram(&self, name: &'static str, labels: &Labels, value: f64, weight: u64) {
        if !self.enabled || !value.is_finite() || value < 0. || weight == 0 {
            return;
        }
        let mut samples = self.samples.lock().unwrap();
        let sample = samples.entry((name, labels.clone())).or_insert_with(|| {
            let bounds = self.buckets[name].clone();
            Sample::Histogram {
                counts: vec![0; bounds.len()],
                bounds,
                sum: 0.,
                count: 0,
            }
        });
        if let Sample::Histogram {
            bounds,
            counts,
            sum,
            count,
        } = sample
        {
            *sum += value * weight as f64;
            *count += weight;
            for (bound, count) in bounds.iter().zip(counts) {
                if value <= *bound {
                    *count += weight;
                }
            }
        }
    }

    pub(crate) fn loads_duration(&self, seconds: f64) {
        self.histogram("get_loads_duration_seconds", &self.labels, seconds, 1);
    }

    pub(crate) fn render(&self) -> String {
        // Release the update lock before formatting or network I/O.
        let samples = self.samples.lock().unwrap().clone();
        let mut text = String::new();
        let mut previous = "";
        for ((name, labels), sample) in samples {
            if name != previous {
                let kind = match sample {
                    Sample::Counter(_) => "counter",
                    Sample::Gauge(_) => "gauge",
                    _ => "histogram",
                };
                // Prometheus 0.0.4 (Python generate_latest) uses the _total
                // suffix in counter HELP/TYPE declarations as well as samples.
                let family = name;
                let _ = writeln!(
                    text,
                    "# HELP sglang:{family} SGLang frontend {name}.\n# TYPE sglang:{family} {kind}"
                );
                previous = name;
            }
            match sample {
                Sample::Counter(v) | Sample::Gauge(v) => sample_line(&mut text, name, &labels, v),
                Sample::Histogram {
                    bounds,
                    counts,
                    sum,
                    count,
                } => {
                    for (bound, n) in bounds
                        .into_iter()
                        .zip(counts)
                        .chain([(f64::INFINITY, count)])
                    {
                        let mut labels = labels.clone();
                        labels.insert(
                            "le".into(),
                            if bound.is_infinite() {
                                "+Inf".into()
                            } else {
                                float_label(bound)
                            },
                        );
                        sample_line(&mut text, &format!("{name}_bucket"), &labels, n as f64);
                    }
                    sample_line(&mut text, &format!("{name}_sum"), &labels, sum);
                    sample_line(&mut text, &format!("{name}_count"), &labels, count as f64);
                }
            }
        }
        text
    }

    pub(crate) fn http(
        self: &Arc<Self>,
        endpoint: String,
        method: String,
        key: Option<String>,
    ) -> HttpMetrics {
        let mut labels = self.http_labels.clone();
        labels.insert("endpoint".into(), endpoint);
        labels.insert("method".into(), method);
        self.add("http_requests_total", &labels, 1., false);
        self.add("http_requests_active", &labels, 1., true);
        let key = key.filter(|_| self.enabled);
        if let Some(key) = &key {
            let mut keys = self.routing_keys.lock().unwrap();
            let count = keys.entry(key.clone()).or_default();
            if *count == 0 {
                self.add("routing_keys_active", &Labels::new(), 1., true);
            }
            *count += 1;
        }
        HttpMetrics {
            metrics: self.clone(),
            labels,
            key,
        }
    }
}

fn float_label(v: f64) -> String {
    super::prometheus::float_to_go_string(v)
}
fn sample_line(text: &mut String, name: &str, labels: &Labels, value: f64) {
    let labels = labels
        .iter()
        .map(|(k, v)| {
            format!(
                "{k}=\"{}\"",
                v.replace('\\', "\\\\")
                    .replace('\n', "\\n")
                    .replace('"', "\\\"")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let _ = writeln!(
        text,
        "sglang:{name}{}{value}",
        if labels.is_empty() {
            " ".into()
        } else {
            format!("{{{labels}}} ")
        }
    );
}

fn resolve_buckets(value: Option<&Value>, default: &[f64], rule: bool) -> Vec<f64> {
    let Some(values) = value.and_then(Value::as_array).filter(|v| !v.is_empty()) else {
        return default.to_vec();
    };
    let number = |v: &Value| v.as_f64().or_else(|| v.as_str()?.parse().ok());
    let mut bounds = if rule {
        match values[0].as_str() {
            Some("default") => default.to_vec(),
            Some("custom") => values[1..].iter().filter_map(number).collect(),
            Some("tse") if values.len() == 4 => {
                let middle = number(&values[1]).unwrap_or(0.);
                let base = number(&values[2]).unwrap_or(2.);
                let count = number(&values[3]).unwrap_or(0.).clamp(0., 10000.) as usize;
                let mut result = vec![middle];
                let mut distance = 1.;
                for _ in 0..count.div_ceil(2) {
                    distance *= base;
                    result.extend([middle + distance, (middle - distance).max(0.)]);
                }
                result
            }
            _ => default.to_vec(),
        }
    } else {
        values.iter().filter_map(number).collect()
    };
    bounds.retain(|v| v.is_finite());
    bounds.sort_by(f64::total_cmp);
    bounds.dedup();
    if bounds.is_empty() {
        default.to_vec()
    } else {
        bounds
    }
}

#[derive(Debug)]
pub struct RequestMetrics {
    metrics: Arc<Metrics>,
    labels: Labels,
    created: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    tokens: u64,
    stream: bool,
    grammar: bool,
    finished: bool,
}
impl RequestMetrics {
    pub(crate) fn configure(&mut self, stream: bool, priority: Option<i64>, custom: &Labels) {
        self.stream = stream;
        self.labels.extend(custom.clone());
        if self.metrics.priority {
            if let Some(priority) = priority.or(self.metrics.default_priority) {
                self.labels.insert("priority".into(), priority.to_string());
            }
        }
    }
    pub(crate) fn request(&mut self, request: &GenerateRequest) {
        self.configure(request.stream, request.priority, &request.custom_labels);
        self.grammar = request.sampling_params.json_schema.is_some()
            || request.sampling_params.regex.is_some()
            || request.sampling_params.ebnf.is_some()
            || request.sampling_params.structural_tag.is_some();
    }
    fn stream_labels(&self) -> Labels {
        let mut labels = self.labels.clone();
        labels.insert("is_streaming".into(), self.stream.to_string());
        labels
    }
    pub(crate) fn chunk(&mut self, chunk: &ChunkEvent) {
        self.chunk_at(chunk, Instant::now());
    }
    fn chunk_at(&mut self, chunk: &ChunkEvent, now: Instant) {
        if self.finished {
            return;
        }
        let m = &self.metrics;
        let aborted = matches!(
            chunk.finish_reason,
            Some(FinishReason::Known(FinishKind::Abort(_)))
        );
        let total = chunk
            .extras
            .as_deref()
            .and_then(|e| e.metrics.as_ref())
            .and_then(|m| m.completion_tokens)
            .unwrap_or_else(|| self.tokens.saturating_add(chunk.completion_tokens));
        let new_tokens = total.saturating_sub(self.tokens);
        let changed = total != self.tokens;
        self.tokens = total;
        if !m.prefill {
            if self.first.is_none() && !aborted {
                self.first = Some(now);
                self.last = Some(now);
                if let Some(ex) = chunk.extras.as_deref().and_then(|e| e.metrics.as_ref()) {
                    if ex.output_emit_time > 0. {
                        let clock = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
                        let elapsed =
                            clock.tv_sec as f64 + clock.tv_nsec as f64 / 1e9 - ex.output_emit_time;
                        m.histogram("outbound_latency_seconds", &self.labels, elapsed, 1);
                    }
                }
                m.histogram(
                    "time_to_first_token_seconds",
                    &self.stream_labels(),
                    now.duration_since(self.created).as_secs_f64(),
                    1,
                );
            } else if let Some(last) = self.last {
                if new_tokens > 0 {
                    m.histogram(
                        "inter_token_latency_seconds",
                        &self.labels,
                        now.duration_since(last).as_secs_f64() / new_tokens as f64,
                        new_tokens,
                    );
                }
                // Retraction decreases restart the baseline, exactly as Python.
                if changed {
                    self.last = Some(now);
                }
            }
        }
        if chunk.finish_reason.is_some() {
            let labels = self.stream_labels();
            m.add(
                "prompt_tokens_total",
                &labels,
                chunk.prompt_tokens as f64,
                false,
            );
            m.add(
                "generation_tokens_total",
                &labels,
                self.tokens as f64,
                false,
            );
            m.add("num_requests_total", &labels, 1., false);
            m.histogram(
                "e2e_request_latency_seconds",
                &labels,
                now.duration_since(self.created).as_secs_f64(),
                1,
            );
            m.histogram(
                "prompt_tokens_histogram",
                &self.labels,
                chunk.prompt_tokens as f64,
                1,
            );
            m.histogram(
                "uncached_prompt_tokens_histogram",
                &self.labels,
                chunk.prompt_tokens.saturating_sub(chunk.cached_tokens) as f64,
                1,
            );
            m.histogram(
                "generation_tokens_histogram",
                &self.labels,
                self.tokens as f64,
                1,
            );
            let metadata = chunk.extras.as_deref().and_then(|e| e.metrics.as_ref());
            if let Some(ex) = metadata {
                if ex.spec_verify_ct > 0 {
                    m.add(
                        "spec_verify_calls_total",
                        &self.labels,
                        ex.spec_verify_ct as f64,
                        false,
                    );
                }
            }
            if chunk.cached_tokens > 0 {
                let details = metadata
                    .and_then(|e| e.cached_tokens_details.as_ref())
                    .filter(|d| !d.is_empty());
                if let Some(details) = details {
                    for source in ["device", "host", "storage"] {
                        if let Some(count) = details.get(source).filter(|n| **n > 0) {
                            let mut labels = self.labels.clone();
                            labels.insert("cache_source".into(), source.into());
                            m.add("cached_tokens_total", &labels, *count as f64, false);
                        }
                    }
                } else {
                    let mut labels = self.labels.clone();
                    labels.insert("cache_source".into(), "total".into());
                    m.add(
                        "cached_tokens_total",
                        &labels,
                        chunk.cached_tokens as f64,
                        false,
                    );
                }
            }
            if self.grammar {
                m.add("num_so_requests_total", &self.labels, 1., false);
            }
            if !m.prefill
                && self.tokens > 1
                && matches!(
                    chunk.finish_reason,
                    Some(FinishReason::Known(
                        FinishKind::Stop { .. } | FinishKind::Length { .. }
                    ))
                )
            {
                if let Some(first) = self.first {
                    m.histogram(
                        "request_time_per_output_token_seconds",
                        &labels,
                        now.duration_since(first).as_secs_f64() / (self.tokens - 1) as f64,
                        1,
                    );
                }
            }
            self.finish(if aborted { "aborted" } else { "completed" });
        }
    }
    pub(crate) fn finish(&mut self, outcome: &'static str) {
        if self.finished {
            return;
        }
        self.finished = true;
        if matches!(outcome, "aborted" | "disconnected") {
            self.metrics
                .add("num_aborted_requests_total", &self.labels, 1., false);
        }
        let mut labels = self.labels.clone();
        labels.insert("outcome".into(), outcome.into());
        self.metrics
            .add("rust_request_outcomes_total", &labels, 1., false);
    }
}
impl Drop for RequestMetrics {
    fn drop(&mut self) {
        self.finish("disconnected");
    }
}

pub(crate) struct HttpMetrics {
    metrics: Arc<Metrics>,
    labels: Labels,
    key: Option<String>,
}
impl HttpMetrics {
    pub(crate) fn response(&self, status: u16) {
        let mut labels = self.labels.clone();
        labels.insert("status_code".into(), status.to_string());
        self.metrics.add("http_responses_total", &labels, 1., false);
    }
}
impl Drop for HttpMetrics {
    fn drop(&mut self) {
        self.metrics
            .add("http_requests_active", &self.labels, -1., true);
        if let Some(key) = &self.key {
            let mut keys = self.metrics.routing_keys.lock().unwrap();
            if let Some(count) = keys.get_mut(key) {
                *count -= 1;
                if *count == 0 {
                    keys.remove(key);
                    self.metrics
                        .add("routing_keys_active", &Labels::new(), -1., true);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{
        config::{LaunchServerInfo, MetricsConfig},
        response::{ChunkExtras, OutputMetrics},
    };
    use serde_json::json;
    use std::time::Duration;

    fn metrics(role: DisaggregationMode) -> Arc<Metrics> {
        Metrics::from_args(&ServerArgs {
            served_model_name: "model".into(),
            disaggregation_mode: role,
            metrics: Some(MetricsConfig {
                multiproc_dir: String::new(),
            }),
            ..Default::default()
        })
    }
    fn value(metrics: &Metrics, name: &str, labels: Labels) -> f64 {
        match metrics
            .samples
            .lock()
            .unwrap()
            .get(&(name, labels))
            .unwrap()
        {
            Sample::Counter(v) | Sample::Gauge(v) => *v,
            Sample::Histogram { sum, .. } => *sum,
        }
    }
    #[test]
    fn histogram_contract_matches_python_names_labels_and_buckets() {
        let contract: Value = serde_json::from_str(include_str!(
            "../../testdata/prometheus_frontend_contract.json"
        ))
        .unwrap();
        let m = metrics(DisaggregationMode::Decode);
        for (name, bounds) in &m.buckets {
            let mut rendered = bounds.iter().map(|v| float_label(*v)).collect::<Vec<_>>();
            rendered.push("+Inf".into());
            assert_eq!(json!(rendered), contract[*name]["buckets"], "{name}");
            let streaming = matches!(
                *name,
                "time_to_first_token_seconds"
                    | "e2e_request_latency_seconds"
                    | "request_time_per_output_token_seconds"
            );
            let mut labels = m.labels.keys().cloned().collect::<Vec<_>>();
            if streaming {
                labels.push("is_streaming".into());
            }
            labels.sort();
            assert_eq!(json!(labels), contract[*name]["labels"], "{name}");
        }
    }

    #[test]
    fn lifecycle_counts_terminal_once_and_keeps_prefill_out_of_decode_latency() {
        for role in [
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Null,
        ] {
            let m = metrics(role);
            let mut request = m.request().unwrap();
            request.stream = true;
            let start = request.created;
            request.chunk_at(
                &ChunkEvent {
                    prompt_tokens: 10,
                    completion_tokens: 1,
                    ..Default::default()
                },
                start + Duration::from_millis(500),
            );
            // A metadata-only frame must not move the ITL baseline.
            request.chunk_at(
                &ChunkEvent {
                    prompt_tokens: 10,
                    ..Default::default()
                },
                start + Duration::from_millis(600),
            );
            let last = ChunkEvent {
                prompt_tokens: 10,
                cached_tokens: 5,
                completion_tokens: 3,
                finish_reason: Some(FinishKind::Length { length: Some(4) }.into()),
                extras: Some(Box::new(ChunkExtras {
                    metrics: Some(OutputMetrics {
                        cached_tokens_details: Some(BTreeMap::from([
                            ("device".into(), 2),
                            ("host".into(), 3),
                        ])),
                        spec_verify_ct: 2,
                        ..Default::default()
                    }),
                    ..Default::default()
                })),
                ..Default::default()
            };
            request.chunk_at(&last, start + Duration::from_millis(800));
            request.chunk_at(&last, start + Duration::from_millis(900));
            request.finish("aborted");
            let stream = request.stream_labels();
            drop(request);
            assert_eq!(value(&m, "num_requests_total", stream.clone()), 1.);
            assert_eq!(value(&m, "generation_tokens_total", stream.clone()), 4.);
            assert_eq!(value(&m, "spec_verify_calls_total", m.labels.clone()), 2.);
            assert_eq!(
                value(&m, "e2e_request_latency_seconds", stream.clone()),
                0.8
            );
            let text = m.render();
            assert!(text.contains("# TYPE sglang:num_requests_total counter"));
            let contract: Value = serde_json::from_str(include_str!(
                "../../testdata/prometheus_frontend_contract.json"
            ))
            .unwrap();
            for ((name, labels), _) in m.samples.lock().unwrap().iter() {
                if let Some(expected) = contract.get(*name) {
                    assert_eq!(
                        json!(labels.keys().collect::<Vec<_>>()),
                        expected["labels"],
                        "{name}"
                    );
                }
            }
            assert!(!text.contains("num_aborted_requests"));
            assert_eq!(
                text.contains("time_to_first_token_seconds"),
                role != DisaggregationMode::Prefill
            );
            if role != DisaggregationMode::Prefill {
                assert_eq!(
                    value(&m, "time_to_first_token_seconds", stream.clone()),
                    0.5
                );
                assert!(
                    (value(&m, "inter_token_latency_seconds", m.labels.clone()) - 0.3).abs() < 1e-9
                );
                assert!(
                    (value(&m, "request_time_per_output_token_seconds", stream) - 0.1).abs() < 1e-9
                );
            }
        }
    }
    #[test]
    fn abort_error_disconnect_do_not_invent_completion_usage() {
        let m = metrics(DisaggregationMode::Decode);
        for outcome in ["aborted", "error", "disconnected"] {
            let mut r = m.request().unwrap();
            r.finish(outcome);
            r.finish(outcome);
            drop(r);
        }
        assert_eq!(
            value(&m, "num_aborted_requests_total", m.labels.clone()),
            2.
        );
        assert!(!m.render().contains("num_requests_total"));
        assert!(!m.render().contains("time_to_first_token_seconds"));
        // Scheduler-reported aborts *do* carry authoritative final usage, as Python does.
        let mut r = m.request().unwrap();
        r.chunk(&ChunkEvent {
            prompt_tokens: 9,
            completion_tokens: 2,
            finish_reason: Some(serde_json::from_value(json!({"type":"abort"})).unwrap()),
            ..Default::default()
        });
        assert_eq!(value(&m, "num_requests_total", r.stream_labels()), 1.);
        assert!(!m.render().contains("time_to_first_token_seconds"));
    }
    #[test]
    fn authoritative_cumulative_usage_survives_retraction_and_metadata_frames() {
        let m = metrics(DisaggregationMode::Decode);
        let mut request = m.request().unwrap();
        let start = request.created;
        for (ms, total, done) in [
            (100, 5, false),
            (200, 5, false),
            (300, 3, false),
            (600, 6, false),
            (700, 6, true),
        ] {
            request.chunk_at(
                &ChunkEvent {
                    prompt_tokens: 10,
                    completion_tokens: 1,
                    finish_reason: done.then(|| FinishKind::Length { length: Some(6) }.into()),
                    extras: Some(Box::new(ChunkExtras {
                        metrics: Some(OutputMetrics {
                            completion_tokens: Some(total),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                start + Duration::from_millis(ms),
            );
        }
        assert_eq!(
            value(&m, "generation_tokens_total", request.stream_labels()),
            6.
        );
        let samples = m.samples.lock().unwrap();
        let Sample::Histogram { sum, count, .. } = samples
            .get(&("inter_token_latency_seconds", m.labels.clone()))
            .unwrap()
        else {
            panic!("histogram")
        };
        assert_eq!(*count, 3);
        assert!((*sum - 0.3).abs() < 1e-9);
    }
    #[test]
    fn configured_labels_buckets_and_routing_key_refcounts() {
        let args=ServerArgs{metrics:Some(MetricsConfig{multiproc_dir:String::new()}),
            launch_server_info:LaunchServerInfo(Arc::new(json!({"enable_priority_scheduling":true,"tokenizer_metrics_allowed_custom_labels":["tenant"],"extra_metric_labels":{"cluster":"x"},"prompt_tokens_buckets":["custom","3","1","3"],"bucket_time_to_first_token":[0.2,0.5]}).as_object().unwrap().clone())),..Default::default()};
        let m = Metrics::from_args(&args);
        assert_eq!(m.buckets["prompt_tokens_histogram"], vec![1., 3.]);
        assert_eq!(m.buckets["time_to_first_token_seconds"], vec![0.2, 0.5]);
        assert!(m.custom_labels(Some(&json!({"rid":"no"}))).is_err());
        let mut r = m.request().unwrap();
        r.configure(
            true,
            Some(2),
            &m.custom_labels(Some(&json!({"tenant":"t"}))).unwrap(),
        );
        assert_eq!(r.labels["priority"], "2");
        assert_eq!(r.labels["tenant"], "t");
        assert_eq!(r.labels["cluster"], "x");
        let first = m.http("/generate".into(), "POST".into(), Some("same".into()));
        let second = m.http("/generate".into(), "POST".into(), Some("same".into()));
        assert_eq!(value(&m, "routing_keys_active", Labels::new()), 1.);
        drop(first);
        assert_eq!(value(&m, "routing_keys_active", Labels::new()), 1.);
        drop(second);
        assert_eq!(value(&m, "routing_keys_active", Labels::new()), 0.);
        assert!(m.routing_keys.lock().unwrap().is_empty());
    }

    #[test]
    fn native_metrics_use_the_same_default_priority_as_scheduler_intake() {
        let args = ServerArgs {
            metrics: Some(MetricsConfig {
                multiproc_dir: String::new(),
            }),
            default_priority_value: Some(7),
            launch_server_info: LaunchServerInfo(Arc::new(
                json!({"enable_priority_scheduling": true})
                    .as_object()
                    .unwrap()
                    .clone(),
            )),
            ..Default::default()
        };
        let metrics = Metrics::from_args(&args);
        let mut request = metrics.request().unwrap();
        request.request(&GenerateRequest::default());
        assert_eq!(request.labels["priority"], "7");
        request.request(&GenerateRequest {
            priority: Some(2),
            ..Default::default()
        });
        assert_eq!(request.labels["priority"], "2");
    }
}
