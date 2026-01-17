// 标签切换功能
$(document).ready(function() {
    $('.tab-btn').click(function() {
        const tabId = $(this).data('tab');

        // 更新标签按钮状态
        $('.tab-btn').removeClass('active');
        $(this).addClass('active');

        // 更新标签内容显示
        $('.tab-content').removeClass('active');
        $('#' + tabId).addClass('active');
    });

    // 初始化两个画布
    initCanvas('digit-canvas');
    initCanvas('sketch-canvas');

    // 手写数字识别按钮事件
    $('#digit-predict').click(function() {
        predictDigit();
    });

    $('#digit-clear').click(function() {
        clearCanvas('digit-canvas');
        $('#digit-result').text('-');
    });

    // 手绘图像检索按钮事件
    $('#sketch-retrieve').click(function() {
        retrieveImages();
    });

    $('#sketch-clear').click(function() {
        clearCanvas('sketch-canvas');
        $('#retrieval-results').empty();
    });
});

// 画布初始化
function initCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext('2d');
    let isDrawing = false;

    // 设置画笔样式
    ctx.lineWidth = 8;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'black';
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // 鼠标事件
    canvas.addEventListener('mousedown', (e) => {
        isDrawing = true;
        const { x, y } = getCanvasCoordinates(canvas, e);
        ctx.beginPath();
        ctx.moveTo(x, y);
    });

    canvas.addEventListener('mousemove', (e) => {
        if (!isDrawing) return;
        const { x, y } = getCanvasCoordinates(canvas, e);
        ctx.lineTo(x, y);
        ctx.stroke();
    });

    canvas.addEventListener('mouseup', () => isDrawing = false);
    canvas.addEventListener('mouseout', () => isDrawing = false);
}

// 获取画布坐标
function getCanvasCoordinates(canvas, e) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
    };
}

// 清除画布
function clearCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

// 手写数字识别
function predictDigit() {
    const canvas = document.getElementById('digit-canvas');
    const dataURL = canvas.toDataURL('image/png');

    $.ajax({
        url: '/predict-digit',
        method: 'POST',
        data: { image: dataURL },
        success: function(response) {
            $('#digit-result').text(response.digit);
        },
        error: function(err) {
            console.error('识别失败:', err);
            alert('识别失败，请重试！');
        }
    });
}

// 手绘图像检索
function retrieveImages() {
    const canvas = document.getElementById('sketch-canvas');
    const dataURL = canvas.toDataURL('image/png');

    $.ajax({
        url: '/retrieve-images',
        method: 'POST',
        data: { sketch: dataURL },
        success: function(response) {
            const resultsContainer = $('#retrieval-results');
            resultsContainer.empty();

            response.images.forEach(imgPath => {
                const img = $('<img>').attr('src', imgPath).addClass('retrieval-item');
                resultsContainer.append(img);
            });
        },
        error: function(err) {
            console.error('检索失败:', err);
            alert('检索失败，请重试！');
        }
    });
}