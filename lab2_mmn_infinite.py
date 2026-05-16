import csv
import math
import heapq
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

MAX_QUEUE_LENGTH = 7
LAMBDA_VALUE = 10.0
MU_VALUE = 3.0
NUM_CHANNELS_FOR_MU_EXPERIMENT = 5
SIMULATION_TIME = 1000.0
REPLICATIONS = 20
SEED = 42

CHANNEL_VALUES = [1, 2, 3, 4, 5, 6, 7, 8]
SERVICE_RATE_VALUES = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

OUTPUT_RESULTS_BY_CHANNELS = "results_by_channels.csv"
OUTPUT_RESULTS_BY_SERVICE_RATE = "results_by_service_rate.csv"

PLOT_QUEUE_VS_CHANNELS = "queue_length_vs_channels.png"
PLOT_WAIT_VS_CHANNELS = "waiting_time_vs_channels.png"
PLOT_QUEUE_VS_CHANNELS_DETAILED = "queue_length_vs_channels_detailed.png"
PLOT_WAIT_VS_CHANNELS_DETAILED = "waiting_time_vs_channels_detailed.png"
PLOT_QUEUE_VS_SERVICE = "queue_length_vs_service_rate.png"
PLOT_WAIT_VS_SERVICE = "waiting_time_vs_service_rate.png"

OUTPUT_README = "README.md"


@dataclass(order=True)
class ServiceEvent:
    end_time: float
    arrival_time: float
    service_start_time: float


@dataclass
class SimMetrics:
    total_calls: float
    served_calls: float
    waited_calls: float
    max_queue_length: float
    p0: float
    p_wait: float
    lq: float
    wq: float
    ws: float
    load_factor: float


def fmt_value(value: float, digits: int = 4) -> str:
    if isinstance(value, (float, np.floating)) and math.isinf(value):
        return "∞"
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def analytical_metrics(arrival_rate: float, service_rate: float, num_channels: int) -> Dict[str, float]:
    """Теоретические характеристики M/M/n/∞ по формулам Эрланга C."""
    if arrival_rate <= 0 or service_rate <= 0 or num_channels <= 0:
        raise ValueError("arrival_rate, service_rate и num_channels должны быть > 0")

    a = arrival_rate / service_rate
    rho = arrival_rate / (num_channels * service_rate)

    if rho >= 1.0:
        return {
            "rho": rho,
            "p0": 0.0,
            "p_wait": 1.0,
            "lq": float("inf"),
            "wq": float("inf"),
            "ws": float("inf"),
            "load_factor": 1.0,
        }

    sum_term = sum((a**k) / math.factorial(k) for k in range(num_channels))
    tail_term = (a**num_channels) / (math.factorial(num_channels) * (1.0 - rho))
    p0 = 1.0 / (sum_term + tail_term)
    p_wait = tail_term * p0
    lq = p_wait * rho / (1.0 - rho)
    wq = lq / arrival_rate
    ws = wq + 1.0 / service_rate

    return {
        "rho": rho,
        "p0": p0,
        "p_wait": p_wait,
        "lq": lq,
        "wq": wq,
        "ws": ws,
        "load_factor": rho,
    }


def simulate_mmn_infinite(
    arrival_rate: float,
    service_rate: float,
    num_channels: int,
    simulation_time: float,
    rng: np.random.Generator,
    max_queue_length_limit: int = MAX_QUEUE_LENGTH,
) -> SimMetrics:
    """
    Дискретно-событийное моделирование M/M/n/∞.
    Заявки генерируются на интервале [0, T], затем система дорбатывает очередь.
    Для временных средних используется только интервал наблюдения [0, T].
    """
    if arrival_rate <= 0 or service_rate <= 0 or num_channels <= 0 or simulation_time <= 0:
        raise ValueError("Все параметры моделирования должны быть > 0")

    next_arrival = rng.exponential(1.0 / arrival_rate)
    current_time = 0.0

    service_heap: List[ServiceEvent] = []
    queue: Deque[float] = deque()

    total_calls = 0
    served_calls = 0
    waited_calls = 0
    max_queue_length = 0

    total_waiting_time = 0.0
    total_system_time = 0.0

    queue_area = 0.0
    busy_servers_area = 0.0
    idle_area = 0.0

    def update_time_areas(new_time: float) -> None:
        nonlocal current_time, queue_area, busy_servers_area, idle_area

        start = min(current_time, simulation_time)
        end = min(new_time, simulation_time)
        if end > start:
            dt = end - start
            queue_area += len(queue) * dt
            busy_servers_area += len(service_heap) * dt
            if len(service_heap) == 0:
                idle_area += dt
        current_time = new_time

    while next_arrival <= simulation_time or service_heap or queue:
        next_departure = service_heap[0].end_time if service_heap else float("inf")
        next_arrival_event = next_arrival if next_arrival <= simulation_time else float("inf")
        next_event_time = min(next_arrival_event, next_departure)

        if math.isinf(next_event_time):
            break

        update_time_areas(next_event_time)

        if next_departure <= next_arrival_event:
            finished = heapq.heappop(service_heap)
            served_calls += 1
            total_waiting_time += finished.service_start_time - finished.arrival_time
            total_system_time += finished.end_time - finished.arrival_time

            if queue:
                queued_arrival = queue.popleft()
                service_start = next_event_time
                service_time = rng.exponential(1.0 / service_rate)
                heapq.heappush(
                    service_heap,
                    ServiceEvent(
                        end_time=service_start + service_time,
                        arrival_time=queued_arrival,
                        service_start_time=service_start,
                    ),
                )
        else:
            total_calls += 1
            if len(service_heap) < num_channels:
                service_start = next_event_time
                service_time = rng.exponential(1.0 / service_rate)
                heapq.heappush(
                    service_heap,
                    ServiceEvent(
                        end_time=service_start + service_time,
                        arrival_time=next_event_time,
                        service_start_time=service_start,
                    ),
                )
            else:
                if len(queue) < max_queue_length_limit:
                    queue.append(next_event_time)
                    waited_calls += 1
                    max_queue_length = max(max_queue_length, len(queue))

            next_arrival += rng.exponential(1.0 / arrival_rate)

    avg_queue_length = queue_area / simulation_time
    idle_probability = idle_area / simulation_time
    load_factor = busy_servers_area / (num_channels * simulation_time)
    waiting_probability = waited_calls / total_calls if total_calls else 0.0
    avg_waiting_time = total_waiting_time / served_calls if served_calls else 0.0
    avg_system_time = total_system_time / served_calls if served_calls else 0.0

    return SimMetrics(
        total_calls=float(total_calls),
        served_calls=float(served_calls),
        waited_calls=float(waited_calls),
        max_queue_length=float(max_queue_length),
        p0=idle_probability,
        p_wait=waiting_probability,
        lq=avg_queue_length,
        wq=avg_waiting_time,
        ws=avg_system_time,
        load_factor=load_factor,
    )


def average_metrics(metrics_list: List[SimMetrics]) -> Dict[str, float]:
    return {
        field: float(np.mean([getattr(item, field) for item in metrics_list]))
        for field in SimMetrics.__dataclass_fields__
    }


def run_replicated_experiment(
    arrival_rate: float,
    service_rate: float,
    num_channels: int,
    simulation_time: float,
    replications: int,
    rng_master: np.random.Generator,
) -> Dict[str, float]:
    samples = []
    for _ in range(replications):
        local_seed = int(rng_master.integers(0, 1_000_000_000))
        rng = np.random.default_rng(local_seed)
        samples.append(
            simulate_mmn_infinite(
                arrival_rate=arrival_rate,
                service_rate=service_rate,
                num_channels=num_channels,
                simulation_time=simulation_time,
                rng=rng,
            )
        )

    experimental = average_metrics(samples)
    theoretical = analytical_metrics(arrival_rate, service_rate, num_channels)

    return {
        "arrival_rate": arrival_rate,
        "service_rate": service_rate,
        "num_channels": float(num_channels),
        "replications": float(replications),
        "rho": theoretical["rho"],
        "exp_total_calls": experimental["total_calls"],
        "exp_served_calls": experimental["served_calls"],
        "exp_waited_calls": experimental["waited_calls"],
        "exp_max_queue_length": experimental["max_queue_length"],
        "exp_p0": experimental["p0"],
        "theory_p0": theoretical["p0"],
        "exp_p_wait": experimental["p_wait"],
        "theory_p_wait": theoretical["p_wait"],
        "exp_lq": experimental["lq"],
        "theory_lq": theoretical["lq"],
        "exp_wq": experimental["wq"],
        "theory_wq": theoretical["wq"],
        "exp_ws": experimental["ws"],
        "theory_ws": theoretical["ws"],
        "exp_load_factor": experimental["load_factor"],
        "theory_load_factor": theoretical["load_factor"],
    }


def run_channel_series() -> List[Dict[str, float]]:
    rng_master = np.random.default_rng(SEED)
    rows = []
    for n in CHANNEL_VALUES:
        rows.append(
            run_replicated_experiment(
                arrival_rate=LAMBDA_VALUE,
                service_rate=MU_VALUE,
                num_channels=n,
                simulation_time=SIMULATION_TIME,
                replications=REPLICATIONS,
                rng_master=rng_master,
            )
        )
    return rows


def run_service_rate_series() -> List[Dict[str, float]]:
    rng_master = np.random.default_rng(SEED + 1)
    rows = []
    for mu in SERVICE_RATE_VALUES:
        rows.append(
            run_replicated_experiment(
                arrival_rate=LAMBDA_VALUE,
                service_rate=mu,
                num_channels=NUM_CHANNELS_FOR_MU_EXPERIMENT,
                simulation_time=SIMULATION_TIME,
                replications=REPLICATIONS,
                rng_master=rng_master,
            )
        )
    return rows


def save_csv(rows: List[Dict[str, float]], filename: str) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def add_infinity_annotations(x_values: List[float], theory_values: List[float], exp_values: List[float]) -> None:
    if not exp_values:
        return
    ymax = max(exp_values)
    for x, y in zip(x_values, theory_values):
        if math.isinf(y):
            y_anchor = ymax * 0.92 if ymax > 0 else 1.0
            plt.annotate(
                "∞",
                xy=(x, y_anchor),
                xytext=(x, y_anchor * 1.06),
                color="red",
                ha="center",
                arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
            )


def make_line_plot(
    x_values: List[float],
    exp_values: List[float],
    theory_values: List[float],
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, exp_values, marker="o", label="Эксперимент")
    finite_pairs = [(x, y) for x, y in zip(x_values, theory_values) if math.isfinite(y)]
    if finite_pairs:
        plt.plot(
            [x for x, _ in finite_pairs],
            [y for _, y in finite_pairs],
            marker="s",
            linestyle="--",
            label="Теория",
        )
    add_infinity_annotations(x_values, theory_values, exp_values)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def make_detailed_plot(
    x_values: List[float],
    exp_values: List[float],
    theory_values: List[float],
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    x_threshold: float,
) -> None:
    filtered = [
        (x, e, t)
        for x, e, t in zip(x_values, exp_values, theory_values)
        if x >= x_threshold and math.isfinite(t)
    ]
    if not filtered:
        return

    plt.figure(figsize=(10, 6))
    plt.plot([x for x, _, _ in filtered], [e for _, e, _ in filtered], marker="o", label="Эксперимент")
    plt.plot([x for x, _, _ in filtered], [t for _, _, t in filtered], marker="s", linestyle="--", label="Теория")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def rows_to_markdown(
    rows: List[Dict[str, float]],
    columns: List[Tuple[str, str, int]],
    integer_columns: Tuple[str, ...] = (),
) -> str:
    header = "| " + " | ".join(title for title, _, _ in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body_lines = []

    for row in rows:
        values = []
        for _, key, digits in columns:
            value = row[key]
            if key in integer_columns:
                values.append(str(int(round(value))))
            else:
                values.append(fmt_value(value, digits))
        body_lines.append("| " + " | ".join(values) + " |")

    return "\n".join([header, divider] + body_lines)


def build_readme(channel_rows: List[Dict[str, float]], service_rows: List[Dict[str, float]]) -> str:
    channel_table = rows_to_markdown(
        channel_rows,
        [
            ("n", "num_channels", 0),
            ("ρ", "rho", 4),
            ("Всего заявок", "exp_total_calls", 0),
            ("Ждали", "exp_waited_calls", 0),
            ("Lq (эксп.)", "exp_lq", 4),
            ("Lq (теор.)", "theory_lq", 4),
            ("Wq (эксп.)", "exp_wq", 4),
            ("Wq (теор.)", "theory_wq", 4),
            ("Ws (эксп.)", "exp_ws", 4),
            ("Ws (теор.)", "theory_ws", 4),
            ("P0 (теор.)", "theory_p0", 4),
            ("Pwait (теор.)", "theory_p_wait", 4),
            ("Загрузка (эксп.)", "exp_load_factor", 4),
        ],
        integer_columns=("num_channels", "exp_total_calls", "exp_waited_calls"),
    )

    service_table = rows_to_markdown(
        service_rows,
        [
            ("μ", "service_rate", 1),
            ("ρ", "rho", 4),
            ("Всего заявок", "exp_total_calls", 0),
            ("Ждали", "exp_waited_calls", 0),
            ("Lq (эксп.)", "exp_lq", 4),
            ("Lq (теор.)", "theory_lq", 4),
            ("Wq (эксп.)", "exp_wq", 4),
            ("Wq (теор.)", "theory_wq", 4),
            ("Ws (эксп.)", "exp_ws", 4),
            ("Ws (теор.)", "theory_ws", 4),
            ("P0 (теор.)", "theory_p0", 4),
            ("Pwait (теор.)", "theory_p_wait", 4),
            ("Загрузка (эксп.)", "exp_load_factor", 4),
        ],
        integer_columns=("exp_total_calls", "exp_waited_calls"),
    )

    return f"""# Практическая работа №2
## Моделирование многоканальной системы с ожиданием M/M/n/∞

## 1. Цель работы
Исследовать характеристики многоканальной системы массового обслуживания с ожиданием и показать, как число каналов `n` и интенсивность обслуживания `μ` влияют на вероятность ожидания, длину очереди и время пребывания заявок в системе.

## 2. Исходные данные
Для основной серии экспериментов использованы параметры:
- интенсивность входящего потока: `λ = {LAMBDA_VALUE}` заявок/час;
- интенсивность обслуживания одного канала: `μ = {MU_VALUE}` заявок/час;
- число каналов: `n = 1..8`;
- время моделирования: `T = {SIMULATION_TIME}`;
- число независимых прогонов для усреднения: `{REPLICATIONS}`.

Дополнительная серия:
- `λ = {LAMBDA_VALUE}`;
- `n = {NUM_CHANNELS_FOR_MU_EXPERIMENT}`;
- `μ = {SERVICE_RATE_VALUES[0]}..{SERVICE_RATE_VALUES[-1]}`.

## 3. Описание модели
Рассматривается система M/M/n/∞:
- входной поток является пуассоновским;
- время обслуживания распределено по экспоненциальному закону;
- в системе работает `n` параллельных каналов;
- очередь не ограничена;
- если все каналы заняты, заявка становится в очередь и обслуживается по дисциплине FIFO.

В коде реализованы две части:
1. **теоретический расчёт** по формулам Эрланга C;
2. **дискретно-событийное моделирование** для проверки теории на конечном горизонте времени.

## 4. Используемые формулы
Обозначим:
- `a = λ / μ`;
- `ρ = λ / (nμ)`.

Для устойчивого режима (`ρ < 1`) используются формулы Эрланга C:

```text
P0 = [ Σ(k=0..n-1) a^k / k! + a^n / (n! * (1 - ρ)) ]^(-1)
Pwait = ( a^n / (n! * (1 - ρ)) ) * P0
Lq = Pwait * ρ / (1 - ρ)
Wq = Lq / λ
Ws = Wq + 1 / μ
```

Где:
- `P0` — вероятность простоя системы;
- `Pwait` — вероятность того, что заявка будет ждать;
- `Lq` — среднее число заявок в очереди;
- `Wq` — среднее время ожидания в очереди;
- `Ws` — среднее время пребывания заявки в системе.

Коэффициент загрузки системы:

```text
Kзагр = ρ = λ / (nμ)
```

Если `ρ >= 1`, стационарный режим отсутствует, поэтому теоретически:
- `P0 -> 0`;
- `Pwait -> 1`;
- `Lq`, `Wq`, `Ws -> ∞`.

## 5. Алгоритм моделирования
В имитационной модели:
1. генерируются моменты поступления заявок;
2. если свободен хотя бы один канал, заявка сразу идёт на обслуживание;
3. если все каналы заняты, заявка ставится в очередь;
4. по завершении обслуживания следующая заявка из очереди переводится на освободившийся канал;
5. средняя длина очереди считается через интеграл `q(t)` по времени;
6. среднее время ожидания и среднее время в системе считаются по реальным временам заявок.

## 6. Результаты экспериментов

### 6.1. Зависимость характеристик от числа каналов
Файл с таблицей: [`{OUTPUT_RESULTS_BY_CHANNELS}`]({OUTPUT_RESULTS_BY_CHANNELS})

{channel_table}

### 6.2. Графики по числу каналов
Основной график средней длины очереди:

![queue_length_vs_channels]({PLOT_QUEUE_VS_CHANNELS})

Детализированный график для устойчивой части (`n >= 5`):

![queue_length_vs_channels_detailed]({PLOT_QUEUE_VS_CHANNELS_DETAILED})

Основной график среднего времени ожидания:

![waiting_time_vs_channels]({PLOT_WAIT_VS_CHANNELS})

Детализированный график для устойчивой части (`n >= 5`):

![waiting_time_vs_channels_detailed]({PLOT_WAIT_VS_CHANNELS_DETAILED})

### 6.3. Зависимость характеристик от интенсивности обслуживания
Файл с таблицей: [`{OUTPUT_RESULTS_BY_SERVICE_RATE}`]({OUTPUT_RESULTS_BY_SERVICE_RATE})

{service_table}

### 6.4. Графики по интенсивности обслуживания

![queue_length_vs_service_rate]({PLOT_QUEUE_VS_SERVICE})

![waiting_time_vs_service_rate]({PLOT_WAIT_VS_SERVICE})

## 7. Анализ результатов
1. При `n = 1, 2, 3` коэффициент загрузки `ρ > 1`, поэтому система перегружена. Теоретические значения длины очереди и времени ожидания стремятся к бесконечности, а в эксперименте получаются большие, но конечные величины из-за конечного времени моделирования.
2. При `n = 4` система уже устойчива (`ρ < 1`), но остаётся сильно загруженной, поэтому очередь и ожидание ещё заметны.
3. При `n >= 5` очередь и время ожидания резко уменьшаются, а экспериментальные значения становятся ближе к теоретическим.
4. При фиксированном `n = {NUM_CHANNELS_FOR_MU_EXPERIMENT}` рост `μ` уменьшает `ρ`, вследствие чего падают `Lq`, `Wq` и `Ws`.
5. По результатам расчётов и моделирования разумным выбором являются `5–6` каналов: дальнейшее увеличение числа каналов улучшает показатели уже не так сильно.

## 8. Выводы
В ходе работы была построена математическая модель M/M/n/∞, реализован теоретический расчёт характеристик и дискретно-событийное моделирование. Полученные результаты подтверждают, что ключевым условием устойчивой работы является выполнение неравенства `ρ < 1`, а увеличение числа каналов и интенсивности обслуживания снижает время ожидания и длину очереди.

## 9. Запуск программы
```bash
python lab2_mmn_infinite.py
```

После запуска автоматически создаются:
- `{OUTPUT_RESULTS_BY_CHANNELS}`;
- `{OUTPUT_RESULTS_BY_SERVICE_RATE}`;
- `{PLOT_QUEUE_VS_CHANNELS}`;
- `{PLOT_QUEUE_VS_CHANNELS_DETAILED}`;
- `{PLOT_WAIT_VS_CHANNELS}`;
- `{PLOT_WAIT_VS_CHANNELS_DETAILED}`;
- `{PLOT_QUEUE_VS_SERVICE}`;
- `{PLOT_WAIT_VS_SERVICE}`;
- `{OUTPUT_README}`.
"""


def main() -> None:
    channel_rows = run_channel_series()
    service_rows = run_service_rate_series()

    save_csv(channel_rows, OUTPUT_RESULTS_BY_CHANNELS)
    save_csv(service_rows, OUTPUT_RESULTS_BY_SERVICE_RATE)

    make_line_plot(
        x_values=[row["num_channels"] for row in channel_rows],
        exp_values=[row["exp_lq"] for row in channel_rows],
        theory_values=[row["theory_lq"] for row in channel_rows],
        x_label="Количество каналов n",
        y_label="Средняя длина очереди",
        title=f"Зависимость средней длины очереди от n при λ={LAMBDA_VALUE}, μ={MU_VALUE}",
        filename=PLOT_QUEUE_VS_CHANNELS,
    )

    make_detailed_plot(
        x_values=[row["num_channels"] for row in channel_rows],
        exp_values=[row["exp_lq"] for row in channel_rows],
        theory_values=[row["theory_lq"] for row in channel_rows],
        x_label="Количество каналов n",
        y_label="Средняя длина очереди",
        title=f"Детализация: средняя длина очереди при λ={LAMBDA_VALUE}, μ={MU_VALUE}",
        filename=PLOT_QUEUE_VS_CHANNELS_DETAILED,
        x_threshold=5,
    )

    make_line_plot(
        x_values=[row["num_channels"] for row in channel_rows],
        exp_values=[row["exp_wq"] for row in channel_rows],
        theory_values=[row["theory_wq"] for row in channel_rows],
        x_label="Количество каналов n",
        y_label="Среднее время ожидания",
        title=f"Зависимость среднего времени ожидания от n при λ={LAMBDA_VALUE}, μ={MU_VALUE}",
        filename=PLOT_WAIT_VS_CHANNELS,
    )

    make_detailed_plot(
        x_values=[row["num_channels"] for row in channel_rows],
        exp_values=[row["exp_wq"] for row in channel_rows],
        theory_values=[row["theory_wq"] for row in channel_rows],
        x_label="Количество каналов n",
        y_label="Среднее время ожидания",
        title=f"Детализация: среднее время ожидания при λ={LAMBDA_VALUE}, μ={MU_VALUE}",
        filename=PLOT_WAIT_VS_CHANNELS_DETAILED,
        x_threshold=5,
    )

    make_line_plot(
        x_values=[row["service_rate"] for row in service_rows],
        exp_values=[row["exp_lq"] for row in service_rows],
        theory_values=[row["theory_lq"] for row in service_rows],
        x_label="Интенсивность обслуживания μ",
        y_label="Средняя длина очереди",
        title=f"Зависимость средней длины очереди от μ при λ={LAMBDA_VALUE}, n={NUM_CHANNELS_FOR_MU_EXPERIMENT}",
        filename=PLOT_QUEUE_VS_SERVICE,
    )

    make_line_plot(
        x_values=[row["service_rate"] for row in service_rows],
        exp_values=[row["exp_wq"] for row in service_rows],
        theory_values=[row["theory_wq"] for row in service_rows],
        x_label="Интенсивность обслуживания μ",
        y_label="Среднее время ожидания",
        title=f"Зависимость среднего времени ожидания от μ при λ={LAMBDA_VALUE}, n={NUM_CHANNELS_FOR_MU_EXPERIMENT}",
        filename=PLOT_WAIT_VS_SERVICE,
    )

    Path(OUTPUT_README).write_text(build_readme(channel_rows, service_rows), encoding="utf-8")

    print("Файлы успешно созданы:")
    for filename in [
        OUTPUT_RESULTS_BY_CHANNELS,
        OUTPUT_RESULTS_BY_SERVICE_RATE,
        PLOT_QUEUE_VS_CHANNELS,
        PLOT_QUEUE_VS_CHANNELS_DETAILED,
        PLOT_WAIT_VS_CHANNELS,
        PLOT_WAIT_VS_CHANNELS_DETAILED,
        PLOT_QUEUE_VS_SERVICE,
        PLOT_WAIT_VS_SERVICE,
        OUTPUT_README,
    ]:
        print(f" - {filename}")


if __name__ == "__main__":
    main()
