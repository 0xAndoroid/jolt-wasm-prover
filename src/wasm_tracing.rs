use serde::Serialize;
use std::sync::Mutex;
use tracing::span::{Attributes, Id};
use tracing::{Event, Metadata, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::Layer;
use wasm_bindgen::JsCast;

static TRACE_EVENTS: Mutex<Vec<TraceEvent>> = Mutex::new(Vec::new());
static START_TIME: Mutex<Option<f64>> = Mutex::new(None);

#[derive(Serialize)]
struct TraceEvent {
    name: &'static str,
    cat: &'static str,
    ph: &'static str,
    ts: f64,
    pid: u32,
    tid: u32,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    args: serde_json::Map<String, serde_json::Value>,
}

fn now_micros() -> f64 {
    // Use js_sys to get performance.now() - works in both window and worker contexts
    let global = js_sys::global();
    let performance = js_sys::Reflect::get(&global, &"performance".into())
        .ok()
        .and_then(|p| p.dyn_into::<web_sys::Performance>().ok());

    match performance {
        Some(perf) => perf.now() * 1000.0,
        None => 0.0,
    }
}

fn timestamp() -> f64 {
    let start = *START_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(now_micros);
    now_micros() - start
}

fn push(meta: &Metadata<'static>, ph: &'static str, ts: f64, args: JsonVisitor) {
    let event = TraceEvent {
        name: meta.name(),
        cat: meta.target(),
        ph,
        ts,
        pid: 1,
        tid: 1,
        args: args.0,
    };
    TRACE_EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(event);
}

struct ChromeTraceLayer;

impl<S> Layer<S> for ChromeTraceLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, _id: &Id, _ctx: Context<'_, S>) {
        let ts = timestamp();
        let mut args = JsonVisitor::default();
        attrs.record(&mut args);
        push(attrs.metadata(), "B", ts, args);
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let ts = timestamp();
        if let Some(span) = ctx.span(&id) {
            push(span.metadata(), "E", ts, JsonVisitor::default());
        }
    }

    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let ts = timestamp();
        let mut args = JsonVisitor::default();
        event.record(&mut args);
        push(event.metadata(), "i", ts, args);
    }
}

#[derive(Default)]
struct JsonVisitor(serde_json::Map<String, serde_json::Value>);

impl tracing::field::Visit for JsonVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(
            field.name().to_string(),
            serde_json::Value::String(format!("{value:?}")),
        );
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.0.insert(
            field.name().to_string(),
            serde_json::Value::Number(value.into()),
        );
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.0.insert(
            field.name().to_string(),
            serde_json::Value::Number(value.into()),
        );
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(
            field.name().to_string(),
            serde_json::Value::String(value.to_string()),
        );
    }
}

pub fn init() {
    use tracing_subscriber::util::SubscriberInitExt;

    let subscriber = tracing_subscriber::registry().with(ChromeTraceLayer);
    let _ = subscriber.try_init();
}

pub fn get_trace_json() -> String {
    let events = TRACE_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    serde_json::to_string(&*events).unwrap_or_else(|_| "[]".to_string())
}

pub fn clear() {
    TRACE_EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    *START_TIME.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
