type Metrics = {
  image: {
    logreg: { accuracy: number; macro_f1: number };
    cnn: { accuracy: number; macro_f1: number };
  };
  audio: {
    logreg: { accuracy: number; macro_f1: number };
    lstm: { accuracy: number; macro_f1: number };
    gru: { accuracy: number; macro_f1: number };
    cnn1d: { accuracy: number; macro_f1: number };
  };
};

type Confusion = {
  image: { logreg: number[][]; cnn: number[][] };
  audio: { logreg: number[][]; lstm: number[][]; gru: number[][]; cnn1d: number[][] };
};

const COLORS = {
  pageBg: "#E9EEF5",
  headerBg: "linear-gradient(135deg, #0F172A, #1E3A8A)",
  headerTitle: "#FFFFFF",
  headerSubtitle: "#cbbfbd",

  cardBg: "#FCFDFE",
  cardBorder: "#D6DEE8",

  title: "#0F172A",
  subtitle: "#475569",

  imageAccent: "#10B981",
  audioAccent: "#3B82F6",

  bestCardLabel: "rgb(248, 255, 249)",
  bestCardNumber: "#FFFFFF",

  bestImageBg: "linear-gradient(135deg, #059669, #34D399)",
  bestImageBorder: "#059669",
  bestImageText: "#FFFFFF",

  bestAudioBg: "linear-gradient(135deg, #2563EB, #60A5FA)",
  bestAudioBorder: "#2563EB",
  bestAudioText: "#FFFFFF",

  sectionTitle: "#0F172A",
  sectionLine: "#CBD5E1",

  heatmapLabel: "#090909",
  heatmapNote: "#64748B",
  heatmapCellBorder: "#e2e8f0",
};

function Card({
  title,
  accuracy,
  macroF1,
}: {
  title: string;
  accuracy: number;
  macroF1: number;
}) {
  const pct = (x: number) => `${(x * 100).toFixed(2)}%`;

  return (
    <div
      style={{
        border: `1px solid ${COLORS.cardBorder}`,
        borderRadius: 12,
        padding: 16,
        background: COLORS.cardBg,
        boxShadow: "0 6px 16px rgba(15, 23, 42, 0.08)",
      }}
    >
      <div
        style={{
          fontWeight: 800,
          fontSize: 15,
          marginBottom: 8,
          color: COLORS.title,
        }}
      >
        {title}
      </div>
      <div style={{ fontSize: 14, color: COLORS.subtitle, lineHeight: 1.7  }}>
        Accuracy: <b style={{ color: COLORS.title }}>{pct(accuracy)}</b>
      </div>
      <div style={{ fontSize: 14, color: COLORS.subtitle }}>
        Macro F1: <b style={{ color: COLORS.title }}>{pct(macroF1)}</b>
      </div>
    </div>
  );
}

const EMOTIONS = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Sad",
  "Surprise",
  "Neutral",
];

function Heatmap({
  matrix,
  title,
  labels = EMOTIONS,
}: {
  matrix: number[][];
  title: string;
  labels?: string[];
}) {
  const maxVal = Math.max(...matrix.flat());

  return (
    <div
      style={{
        border: `1px solid ${COLORS.cardBorder}`,
        borderRadius: 12,
        background: COLORS.cardBg,
        padding: 16,
        overflowX: "auto",
      }}
    >
      <div style={{ fontWeight: 800, marginBottom: 10, color: COLORS.title }}>
        {title}
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: `140px repeat(${matrix[0].length}, 56px)`,
          gap: 4,
          alignItems: "center",
        }}
      >
        <div />

        {labels.map((lab) => (
          <div
            key={`col-${lab}`}
            style={{
              fontSize: 12,
              fontWeight: 800,
              color: COLORS.heatmapLabel,
              textAlign: "center",
              padding: "4px 2px",
            }}
          >
            {lab}
          </div>
        ))}

        {matrix.map((row, r) => (
          <div key={`row-${r}`} style={{ display: "contents" }}>
            <div
              style={{
                fontSize: 12,
                fontWeight: 800,
                color: COLORS.heatmapLabel,
                padding: "4px 6px",
              }}
            >
              True: {labels[r]}
            </div>

            {row.map((val, c) => {
              const t = maxVal === 0 ? 0 : val / maxVal;

              const bg = `rgba(29, 78, 216, ${0.25 + t * 0.75})`;

              return (
                <div
                  key={`${r}-${c}`}
                  title={`True: ${labels[r]} | Pred: ${labels[c]} | Count: ${val}`}
                  style={{
                    backgroundColor: bg,
                    border: `1px solid ${COLORS.heatmapCellBorder}`,
                    borderRadius: 8,
                    height: 40,
                    width: 56,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 12,
                    fontWeight: 800,
                    color: t > 0.45 ? "white" : COLORS.title,
                    userSelect: "none",
                  }}
                >
                  {val}
                </div>
              );
            })}
          </div>
        ))}
      </div>

      <p style={{ marginTop: 10, color: COLORS.heatmapNote, fontSize: 13 }}>
        Rows are <b>true labels</b>. Columns are <b>predicted labels</b>. Darker = more.
      </p>
    </div>
  );
}

function getBestModel(models: Record<string, { accuracy: number; macro_f1: number }>) {
  let bestName = "";
  let bestMetrics = { accuracy: -1, macro_f1: -1 };

  for (const [name, values] of Object.entries(models)) {
    if (values.accuracy > bestMetrics.accuracy) {
      bestName = name;
      bestMetrics = values;
    }
  }

  return { name: bestName, ...bestMetrics };
}

export default async function Home() {
  const [mRes, cRes] = await Promise.all([
    fetch("http://127.0.0.1:8000/metrics", { cache: "no-store" }),
    fetch("http://127.0.0.1:8000/confusion", { cache: "no-store" }),
  ]);

  const metrics: Metrics = await mRes.json();
  const confusion: Confusion = await cRes.json();

  const bestImage = getBestModel(metrics.image);
  const bestAudio = getBestModel(metrics.audio);

  return (
    <main
      style={{
        padding: 24,
        fontFamily: "sans-serif",
        background: COLORS.pageBg,
        minHeight: "100vh",
        
      }}
    >
      <div
      style={{
        background: "linear-gradient(135deg,#0F172A,#1E3A8A)",
        borderRadius: 20,
        padding: "30px 34px",
        marginBottom: 26,
        boxShadow: "0 10px 30px rgba(15,23,42,0.25)",
      }}
    >
      <h1
        style={{
          fontSize: 34,
          fontWeight: 900,
          margin: 0,
          color: "white",
        }}
      >
        Emotion Recognition Dashboard
      </h1>

      <p
        style={{
          marginTop: 8,
          marginBottom: 0,
          color: "#CBD5E1",
          fontSize: 15,
        }}
      >
        Live metrics from FastAPI endpoints: /metrics and /confusion
      </p>
    </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
          gap: 12,
          marginBottom: 20,
        }}
      >
        <div
          style={{
            background: COLORS.bestImageBg,
            border: `1px solid ${COLORS.bestImageBorder}`,
            borderRadius: 12,
            padding: 16,
          }}
        >
          <div
            style={{
              fontSize: 13,
              fontWeight: 800,
              color: COLORS.bestImageText,
              marginBottom: 6,
            }}
          >
            🖼 BEST IMAGE MODEL
          </div>
          <div style={{ fontSize: 20, fontWeight: 900, color: COLORS.bestCardLabel }}>
            {bestImage.name.toUpperCase()}
          </div>
          <div style={{ marginTop: 6, color: COLORS.bestCardLabel }}>
            Accuracy: <b style={{ color: COLORS.bestCardNumber  }}>{(bestImage.accuracy * 100).toFixed(2)}%</b>
          </div>
          <div style={{ color: COLORS.bestCardLabel }}>
            Macro F1: <b style={{ color: COLORS.bestCardNumber  }}>{(bestImage.macro_f1 * 100).toFixed(2)}%</b>
          </div>
        </div>

        <div
          style={{
            background: COLORS.bestAudioBg,
            border: `1px solid ${COLORS.bestAudioBorder}`,
            borderRadius: 12,
            padding: 16,
          }}
        >
          <div
            style={{
              fontSize: 13,
              fontWeight: 800,
              color: COLORS.bestAudioText,
              marginBottom: 6,
            }}
          >
            🎧 BEST AUDIO MODEL
          </div>
          <div style={{ fontSize: 20, fontWeight: 900, color: COLORS.bestCardLabel }}>
            {bestAudio.name.toUpperCase()}
          </div>
          <div style={{ marginTop: 6, color: COLORS.bestCardLabel }}>
            Accuracy: <b style={{ color: COLORS.bestCardNumber  }}>{(bestAudio.accuracy * 100).toFixed(2)}%</b>
          </div>
          <div style={{ color: COLORS.bestCardLabel }}>
            Macro F1: <b style={{ color: COLORS.bestCardNumber  }}>{(bestAudio.macro_f1 * 100).toFixed(2)}%</b>
          </div>
        </div>
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          marginTop: 18,
          marginBottom: 10,
        }}
      >
        <div
          style={{
            width: 6,
            height: 22,
            background: COLORS.imageAccent,
            borderRadius: 3,
           }}
          />

        <h2
          style={{
            fontSize: 18,
            fontWeight: 900,
            margin: 0,
            color: COLORS.sectionTitle,
          }}
        >
          🖼 Image Models
      </h2>
    </div>

    <div
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
        gap: 12,
        marginBottom: 18,
      }}
    >
        <Card
          title="Logistic Regression (Image)"
          accuracy={metrics.image.logreg.accuracy}
          macroF1={metrics.image.logreg.macro_f1}
        />
        <Card
          title="CNN (Image)"
          accuracy={metrics.image.cnn.accuracy}
          macroF1={metrics.image.cnn.macro_f1}
        />
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          marginTop: 18,
          marginBottom: 10,
         }}
      >
        <div
          style={{
            width: 6,
            height: 22,
            background: COLORS.audioAccent,
            borderRadius: 3,
          }}
        />

        <h2
          style={{
            fontSize: 18,
            fontWeight: 900,
            margin: 0,
            color: COLORS.sectionTitle,
          }}
        >
          🎧 Audio Models
        </h2>
      </div>


      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
          gap: 12,
          marginBottom: 18,
        }}
      >
        <Card
          title="Logistic Regression (Audio)"
          accuracy={metrics.audio.logreg.accuracy}
          macroF1={metrics.audio.logreg.macro_f1}
        />
        <Card
          title="LSTM (Audio)"
          accuracy={metrics.audio.lstm.accuracy}
          macroF1={metrics.audio.lstm.macro_f1}
        />
        <Card
          title="GRU (Audio)"
          accuracy={metrics.audio.gru.accuracy}
          macroF1={metrics.audio.gru.macro_f1}
        />
        <Card
          title="CNN1D (Audio)"
          accuracy={metrics.audio.cnn1d.accuracy}
          macroF1={metrics.audio.cnn1d.macro_f1}
        />
      </div>

      <h2
        style={{
          fontSize: 18,
          fontWeight: 900,
          marginBottom: 10,
          color: COLORS.sectionTitle,
          textTransform: "uppercase",
          letterSpacing: 0.6,
        }}
      >
        Confusion Matrices
      </h2>

      <div
       style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(520px, 1fr))",
        gap: 18,
        }}
        >
        <Heatmap
          title="Image Logistic Regression Confusion Matrix (7×7)"
          matrix={confusion.image.logreg}
        />

        <Heatmap
          title="Image CNN Confusion Matrix (7×7)"
          matrix={confusion.image.cnn}
        />

        <Heatmap
          title="Audio Logistic Regression Confusion Matrix (7×7)"
          matrix={confusion.audio.logreg}
        />

        <Heatmap
          title="Audio LSTM Confusion Matrix (7×7)"
          matrix={confusion.audio.lstm}
        />

        <Heatmap
          title="Audio GRU Confusion Matrix (7×7)"
          matrix={confusion.audio.gru}
        />

        <Heatmap
          title="Audio CNN1D Confusion Matrix (7×7)"
          matrix={confusion.audio.cnn1d}
        />
      </div>
    </main>
  );
}