let model;

const ClassesDir = {
    1: {
        name: 'Lubang',
        id: 1,
    },
    2: {
        name: 'Retak',
        id: 2,
    },
    3: {
        name: 'Tambalan',
        id: 3,
    }
};

async function loadModel() {
    model = await tf.loadGraphModel('tfjs_model/model.json');
    console.log('Model loaded successfully');
}

loadModel();

document.getElementById('imageUpload').addEventListener('change', async (event) => {
    const file = event.target.files[0];
    const reader = new FileReader();

    reader.onload = function (e) {
        const img = document.getElementById('uploadedImage');
        img.src = e.target.result;
        img.onload = async function () {
            await predict(img);
        }
    };

    reader.readAsDataURL(file);
});


async function predict(image) {
    const canvas = document.getElementById('canvas');
    const context = canvas.getContext('2d');
    canvas.width = image.width;
    canvas.height = image.height;
    context.drawImage(image, 0, 0, image.width, image.height);

    // Preprocess the image to match input shape expected by the model
    const imgTensor = tf.browser.fromPixels(image)
        .resizeNearestNeighbor([300, 300]) // Resize to the model's expected input shape
        .toInt() // Convert tensor to int32
        .expandDims(0);

    console.log(imgTensor);

    // Debugging: Check shape and dtype
    console.log('Tensor Shape:', imgTensor.shape);
    console.log('Tensor Dtype:', imgTensor.dtype);

    // Perform prediction using executeAsync
    const prediction = await model.executeAsync(imgTensor);
    console.log(prediction);

    // const boxes = await prediction[0].arraySync(); // Boxes tensor
    // const scores = await prediction[3].arraySync(); // Scores tensor
    // const classes = await prediction[4].dataSync(); // Classes tensor

    // Assuming prediction is an array of tensors, e.g., [boxes, scores, classes, num_detections]
    const boxes = await prediction[5].arraySync(); // Boxes tensor
    const scores = await prediction[4].arraySync(); // Scores tensor
    const classes = await prediction[0].dataSync(); // Classes tensor
    // const scores2 = await prediction[2].arraySync();
    // const scores3 = await prediction[1].arraySync();
    // const scores4 = await prediction[5].arraySync();
    // const scores5 = await prediction[6].arraySync();

    console.log("Boxes Object:", boxes[0]);
    console.log("Scores Object:", scores[0]);
    console.log("Classes Number:", classes[0]);
    // console.log("Scores2:", scores2[0]);
    // console.log("Scores3:", scores3[0]);
    // console.log("Scores4:", scores4[0]);
    // console.log("Scores5:", scores5[0]);

    // console.log("Number of boxes:", boxes[0].length);
    // console.log("Number of scores:", scores[0].length);
    // console.log(classes);

    // Process predictions
    drawBoundingBoxes(context, boxes[0], scores[0], classes);
}

function drawBoundingBoxes(context, boxes, scores, classes) {
    const threshold = 0.5; // Confidence threshold

    for (let i = 0; i < scores.length; i++) {
        if (scores[i] > threshold) {
            const [y1, x1, y2, x2] = boxes[i];
            const classIndex = classes[i];

            // Lookup label using label map
            const labelObject = ClassesDir[classIndex];
            if (!labelObject) {
                console.error("Label not found for class index:", classIndex);
                continue; // Skip if label not found
            }
            const labelName = labelObject.name; // Access the 'name' property
            const text = `${labelName}: ${scores[i].toFixed(2)}`;

            // Scale coordinates to canvas size
            const rectX = x1 * context.canvas.width;
            const rectY = y1 * context.canvas.height;
            const rectWidth = (x2 - x1) * context.canvas.width;
            const rectHeight = (y2 - y1) * context.canvas.height;

            // Draw bounding box
            context.beginPath();
            context.rect(rectX, rectY, rectWidth, rectHeight);
            context.lineWidth = 2;
            context.strokeStyle = 'red';
            context.stroke();

            // Set text style
            context.font = '16px Arial';
            context.fillStyle = 'yellow';

            // Draw label ensuring it's always visible
            const textX = rectX;
            const textY = rectY > 10 ? rectY - 5 : 15; // Adjust to prevent drawing above canvas

            context.fillText(text, textX, textY);
        }
    }
}

// function drawBoundingBoxes(context, boxes, scores, classes) {
//     const threshold = 0.6; // Confidence threshold

//     for (let i = 0; i < scores.length; i++) {
//         if (scores[i] > threshold) {
//             const [y1, x1, y2, x2] = boxes[i];
//             const classIndex = classes[i];

//             console.log("Predicted Class Index:", classIndex);

//             // Lookup label using label map
//             const label = ClassesDir[classIndex];

//             const text = `${label}: ${scores[i].toFixed(2)}`;

//             // Draw bounding box
//             context.beginPath();
//             context.rect(x1 * context.canvas.width, y1 * context.canvas.height,
//                 (x2 - x1) * context.canvas.width, (y2 - y1) * context.canvas.height);
//             context.lineWidth = 2;
//             context.strokeStyle = 'red';
//             context.fillStyle = 'red';
//             context.stroke();

//             // Draw label
//             context.fillText(text, x1 * context.canvas.width, y1 * context.canvas.height > 10 ? y1 * context.canvas.height - 5 : 10);
//         }
//     }
// }
