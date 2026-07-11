/**
 * Analytics dashboard: fetches /api/v1/analytics once and renders all charts.
 */
(async function () {
  const response = await fetch("/api/v1/analytics");
  if (!response.ok) {
    console.error("Failed to load analytics", response.status);
    return;
  }
  const data = await response.json();

  document.getElementById("stat-patients").textContent = data.totals.patients;
  document.getElementById("stat-predictions").textContent = data.totals.predictions;

  const RISK_COLORS = { Low: "#198754", Medium: "#fd7e14", High: "#dc3545" };
  const PRIMARY = "#2c7fb8";
  const noLegend = { plugins: { legend: { display: false } } };

  function riskChart(canvasId, counts) {
    const labels = ["Low", "Medium", "High"];
    new Chart(document.getElementById(canvasId), {
      type: "doughnut",
      data: {
        labels,
        datasets: [{
          data: labels.map((label) => counts[label] || 0),
          backgroundColor: labels.map((label) => RISK_COLORS[label]),
        }],
      },
    });
  }

  riskChart("chart-risk-diabetes", data.risk_distribution.diabetes || {});
  riskChart("chart-risk-heart", data.risk_distribution.heart_disease || {});

  new Chart(document.getElementById("chart-disease-counts"), {
    type: "bar",
    data: {
      labels: Object.keys(data.disease_counts).map((key) => key.replace("_", " ")),
      datasets: [{ data: Object.values(data.disease_counts), backgroundColor: PRIMARY }],
    },
    options: noLegend,
  });

  new Chart(document.getElementById("chart-trend"), {
    type: "line",
    data: {
      labels: data.prediction_trends.map((point) => point.month),
      datasets: [{
        data: data.prediction_trends.map((point) => point.count),
        borderColor: PRIMARY,
        fill: false,
        tension: 0.25,
      }],
    },
    options: noLegend,
  });

  new Chart(document.getElementById("chart-age"), {
    type: "bar",
    data: {
      labels: data.age_distribution.labels,
      datasets: [{ data: data.age_distribution.counts, backgroundColor: PRIMARY }],
    },
    options: noLegend,
  });

  new Chart(document.getElementById("chart-gender"), {
    type: "pie",
    data: {
      labels: Object.keys(data.gender_distribution),
      datasets: [{
        data: Object.values(data.gender_distribution),
        backgroundColor: ["#2c7fb8", "#e377c2", "#7f7f7f"],
      }],
    },
  });

  new Chart(document.getElementById("chart-bmi"), {
    type: "bar",
    data: {
      labels: Object.keys(data.bmi_distribution),
      datasets: [{ data: Object.values(data.bmi_distribution), backgroundColor: PRIMARY }],
    },
    options: noLegend,
  });

  new Chart(document.getElementById("chart-probability"), {
    type: "bar",
    data: {
      labels: data.probability_histograms.diabetes.labels,
      datasets: [
        {
          label: "Diabetes",
          data: data.probability_histograms.diabetes.counts,
          backgroundColor: "#2c7fb8",
        },
        {
          label: "Heart disease",
          data: data.probability_histograms.heart_disease.counts,
          backgroundColor: "#dc3545",
        },
      ],
    },
  });
})();
