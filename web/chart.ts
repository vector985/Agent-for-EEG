export type PowerRow = { channel: string; power: number; unit: string; band: [number, number] };
export type LineData = {
  kind: "spectrum" | "erp";
  x: number[];
  series: number[][];
  labels: string[];
  channel_count?: number;
  channel?: string;
  trial_counts?: number[];
};
export type Visualization = {
  power: PowerRow[];
  line: LineData | null;
  files: { artifact: string; name: string; url?: string }[];
};

const COLORS = ["#087c70", "#416ec0", "#a45d19", "#8d50a5", "#354b55", "#a14857"];
export const displayNumber = (value: number, digits = 2) =>
  new Intl.NumberFormat("zh-CN", { maximumFractionDigits: digits }).format(value);

type Bounds = { left: number; right: number; top: number; bottom: number };

export class Chart {
  private canvas: HTMLCanvasElement;
  private legend: HTMLElement;
  private readout: HTMLOutputElement;
  private data: Visualization | null = null;
  private view: "line" | "power" = "line";
  private hiddenSeries = new Set<number>();
  private cursor: number | null = null;

  constructor(canvas: HTMLCanvasElement, legend: HTMLElement, readout: HTMLOutputElement) {
    this.canvas = canvas;
    this.legend = legend;
    this.readout = readout;
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement!);
    canvas.addEventListener("pointermove", (event) => {
      this.cursor = event.offsetX;
      this.draw();
    });
    canvas.addEventListener("pointerleave", () => {
      this.cursor = null;
      this.draw();
    });
  }

  show(data: Visualization | null, view: "line" | "power") {
    if (this.data !== data) this.hiddenSeries.clear();
    this.data = data;
    this.view = view;
    this.cursor = null;
    this.legend.replaceChildren();
    if (view === "line" && data?.line) {
      data.line.labels.forEach((label, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-pressed", String(!this.hiddenSeries.has(index)));
        const mark = document.createElement("span");
        mark.className = `legend-${index}`;
        mark.textContent = "●";
        mark.setAttribute("aria-hidden", "true");
        button.append(mark, label);
        button.addEventListener("click", () => {
          if (this.hiddenSeries.has(index)) this.hiddenSeries.delete(index);
          else if (this.hiddenSeries.size + 1 < data.line!.labels.length) this.hiddenSeries.add(index);
          button.setAttribute("aria-pressed", String(!this.hiddenSeries.has(index)));
          this.draw();
        });
        this.legend.append(button);
      });
    }
    this.draw();
  }

  private draw() {
    const { canvas, readout } = this;
    readout.hidden = true;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!this.data || !width || !height) return;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "12px Consolas, ui-monospace, monospace";
    ctx.textBaseline = "middle";
    const bounds = { left: 50, right: width - 15, top: 29, bottom: height - 40 };
    if (this.view === "power") this.drawBars(ctx, bounds, this.data.power.slice(0, 16));
    else if (this.data.line) this.drawLines(ctx, bounds, this.data.line);
  }

  private grid(ctx: CanvasRenderingContext2D, area: Bounds, low: number, high: number, unit: string) {
    const y = (value: number) => area.bottom - (value - low) / (high - low) * (area.bottom - area.top);
    ctx.textAlign = "left";
    ctx.fillStyle = "#4b6257";
    ctx.fillText(unit, 8, 12);
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = low + tick / 4 * (high - low);
      ctx.strokeStyle = "#e3eae3";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(area.left, y(value));
      ctx.lineTo(area.right, y(value));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(displayNumber(value, 1), area.left - 7, y(value));
    }
    return y;
  }

  private drawLines(ctx: CanvasRenderingContext2D, area: Bounds, data: LineData) {
    const active = data.series.flatMap((values, index) => this.hiddenSeries.has(index) ? [] : values);
    if (!active.length || data.x.length < 2) return;
    const first = data.x[0];
    const last = data.x.at(-1)!;
    const x = (value: number) => area.left + (value - first) / (last - first) * (area.right - area.left);
    const low = Math.min(...active);
    const high = Math.max(...active);
    const padding = Math.max((high - low) * 0.06, 0.01);
    const erp = data.kind === "erp";
    const band = this.data?.power[0]?.band;
    if (!erp && band && band[1] > first && band[0] < last) {
      const from = x(Math.max(first, band[0]));
      const to = x(Math.min(last, band[1]));
      ctx.fillStyle = "#e8f2e9";
      ctx.fillRect(from, area.top, to - from, area.bottom - area.top);
    }
    const y = this.grid(ctx, area, low - padding, high + padding, erp ? "µV" : "dB re 1 µV²/Hz");
    for (let tick = 0; tick <= 5; tick += 1) {
      const value = first + tick / 5 * (last - first);
      ctx.fillStyle = "#4b6257";
      ctx.textAlign = "center";
      ctx.fillText(displayNumber(value, 1), x(value), area.bottom + 15);
    }
    ctx.textAlign = "right";
    ctx.fillText(erp ? "ms" : "Hz", area.right, area.bottom + 30);
    if (erp && first < 0 && last > 0) this.verticalLine(ctx, area, x(0));
    data.series.forEach((values, index) => {
      if (this.hiddenSeries.has(index)) return;
      ctx.beginPath();
      ctx.strokeStyle = COLORS[index];
      ctx.lineWidth = index === 0 ? 1.9 : 1.2;
      values.forEach((value, position) => {
        if (position === 0) ctx.moveTo(x(data.x[position]), y(value));
        else ctx.lineTo(x(data.x[position]), y(value));
      });
      ctx.stroke();
    });
    if (this.cursor === null || this.cursor < area.left || this.cursor > area.right) return;
    const cursor = this.cursor;
    const nearest = data.x.reduce((best, value, index) => (
      Math.abs(x(value) - cursor) < Math.abs(x(data.x[best]) - cursor) ? index : best
    ), 0);
    this.verticalLine(ctx, area, x(data.x[nearest]));
    const series = data.series.findIndex((_row, index) => !this.hiddenSeries.has(index));
    this.readout.textContent = `${displayNumber(data.x[nearest])} ${erp ? "ms" : "Hz"} · ${data.labels[series]} ${displayNumber(data.series[series][nearest])} ${erp ? "µV" : "dB"}`;
    this.readout.hidden = false;
  }

  private drawBars(ctx: CanvasRenderingContext2D, area: Bounds, rows: PowerRow[]) {
    if (!rows.length) return;
    const unit = rows[0].unit === "fraction" ? "比例" : rows[0].unit;
    const max = Math.max(...rows.map((row) => row.power), 1e-6);
    const y = this.grid(ctx, area, 0, max * 1.12, unit);
    const span = (area.right - area.left) / rows.length;
    const width = Math.max(1, Math.min(36, span * 0.54));
    rows.forEach((row, index) => {
      const center = area.left + (index + 0.5) * span;
      const top = y(row.power);
      ctx.fillStyle = index % 2 === 0 ? "#32755d" : "#71a48d";
      ctx.fillRect(center - width / 2, top, width, area.bottom - top);
      ctx.fillStyle = "#557374";
      ctx.textAlign = "center";
      ctx.fillText(row.channel, center, area.bottom + 15, span - 3);
      if (this.cursor !== null && Math.abs(this.cursor - center) < span / 2) {
        this.readout.textContent = `${row.channel} · ${displayNumber(row.power, 5)} ${unit}`;
        this.readout.hidden = false;
      }
    });
  }

  private verticalLine(ctx: CanvasRenderingContext2D, area: Bounds, x: number) {
    ctx.strokeStyle = "#86aaa4";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, area.top);
    ctx.lineTo(x, area.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}
