// 页面加载完成后初始化图表
$(document).ready(function() {
    initAccuracyChart();
    initModelComparisonChart();
});

// 准确率曲线图
function initAccuracyChart() {
    const ctx = document.getElementById('accuracy-chart').getContext('2d');

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'],
            datasets: [
                {
                    label: 'CNN准确率',
                    data: [85.2, 89.7, 92.3, 94.5, 95.8, 96.7, 97.5, 98.1, 98.4, 98.6],
                    borderColor: '#3498db',
                    backgroundColor: 'rgba(52, 152, 219, 0.1)',
                    fill: true,
                    tension: 0.3
                },
                {
                    label: '全连接网络准确率',
                    data: [72.1, 78.5, 83.2, 86.7, 88.9, 90.1, 91.2, 91.8, 92.1, 92.3],
                    borderColor: '#e74c3c',
                    backgroundColor: 'rgba(231, 76, 60, 0.1)',
                    fill: true,
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: '模型训练准确率变化曲线',
                    font: { size: 16 }
                },
                legend: {
                    position: 'bottom'
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    min: 70,
                    title: {
                        display: true,
                        text: '准确率（%）'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: '训练轮次'
                    }
                }
            }
        }
    });
}

// 模型对比图表
function initModelComparisonChart() {
    const ctx = document.getElementById('model-comparison-chart').getContext('2d');

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['参数量（M）', '运行时间（ms）', '准确率（%）'],
            datasets: [
                {
                    label: '全连接网络',
                    data: [4.8, 12.5, 92.3],
                    backgroundColor: '#e74c3c'
                },
                {
                    label: '卷积神经网络',
                    data: [1.2, 8.7, 98.6],
                    backgroundColor: '#3498db'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: '卷积网络 vs 全连接网络 对比',
                    font: { size: 16 }
                },
                legend: {
                    position: 'bottom'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: '数值'
                    }
                }
            }
        }
    });
}