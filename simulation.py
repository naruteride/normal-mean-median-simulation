import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure
from scipy.stats import chi2

# 표본 한 개의 크기(n)와 독립적인 반복 횟수(B)를 구분한다.
sample_size = 100
repetitions = 100
population_variance = 1.0
alpha = 0.05
rng = np.random.default_rng(int("1181"))

# 매회 새 표본을 뽑고, 같은 관측값 100개에서 평균과 중앙값을 구한다.
sample_means = []
sample_medians = []
for _ in range(repetitions):
    sample = rng.standard_normal(size=sample_size)
    sample_means.append(np.mean(sample))
    sample_medians.append(np.median(sample))

# 반복해서 얻은 추정값들의 분산을 구한다. ddof=1이면 분모는 B-1이다.
mean_variance = np.var(sample_means, ddof=1)
median_variance = np.var(sample_medians, ddof=1)
theoretical_mean_variance = population_variance / sample_size

# H0: 표본평균의 분산은 1/100이다. H1: 표본평균의 분산은 1/100과 다르다.
degrees_of_freedom = repetitions - 1
chi_square_statistic = degrees_of_freedom * mean_variance / theoretical_mean_variance
left_tail = chi2.cdf(chi_square_statistic, df=degrees_of_freedom)
right_tail = chi2.sf(chi_square_statistic, df=degrees_of_freedom)
p_value = 2 * min(left_tail, right_tail)

# 두 그림에 적용할 한글 글꼴을 고른다.
available_fonts = font_manager.get_font_names()
for font in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"):
    if font in available_fonts:
        rcParams["font.family"] = font
        break
rcParams["axes.unicode_minus"] = False

# 두 자료를 모두 포함하는 12개 구간을 만들고, 각 구간의 개수를 B로 나눈다.
bin_edges = np.histogram_bin_edges(sample_means + sample_medians, bins=12)
mean_counts, _ = np.histogram(sample_means, bins=bin_edges)
median_counts, _ = np.histogram(sample_medians, bins=bin_edges)
mean_frequencies = mean_counts / repetitions
median_frequencies = median_counts / repetitions
y_limit = max(mean_frequencies.max(), median_frequencies.max()) + 0.02

for statistic, frequencies, color in [
    ("표본평균", mean_frequencies, "#28708A"),
    ("표본중앙값", median_frequencies, "#A75132"),
]:
    title = f"{statistic}의 상대도수 히스토그램"
    figure = Figure(figsize=(7, 4), layout="constrained")
    axis = figure.subplots()
    axis.bar(bin_edges[:-1], frequencies, width=np.diff(bin_edges), align="edge",
             color=color, edgecolor="white")
    axis.set(title=title, xlabel=statistic, ylabel="상대도수",
             xlim=(bin_edges[0], bin_edges[-1]), ylim=(0, y_limit))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(f"{title}.png", dpi=180)

print(f"표본평균 {repetitions}개의 표본분산 = {mean_variance:.8f}")
print(f"표본중앙값 {repetitions}개의 표본분산 = {median_variance:.8f}")
print(f"표본평균 분산의 이론값 = {theoretical_mean_variance:.8f}")
print(f"카이제곱 검정통계량 = {chi_square_statistic:.6f}")
print(f"자유도 = {degrees_of_freedom}")
print(f"양측 p-value = {p_value:.6f}")

# 계산된 분산과 p-value를 기준으로 두 문장의 결론을 출력한다.
if mean_variance < median_variance:
    print("이번 실험에서는 표본평균의 분산이 표본중앙값의 분산보다 작았다.")
elif mean_variance > median_variance:
    print("이번 실험에서는 표본중앙값의 분산이 표본평균의 분산보다 작았다.")
else:
    print("이번 실험에서는 표본평균의 분산과 표본중앙값의 분산이 같았다.")

evidence = "있다" if p_value < alpha else "부족하다"
print(f"양측 p-value가 {p_value:.6f}이므로 유의수준 {alpha}에서 "
      f"표본평균의 분산이 이론값 {theoretical_mean_variance:g}과 다르다고 볼 근거가 {evidence}.")
