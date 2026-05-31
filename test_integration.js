const fs = require('fs');
const path = require('path');

async function testIntegration() {
  console.log('=== BrailleVision Integration Test ===');

  // Path to the test image
  const imagePath = path.join(
    __dirname,
    '../Braille Detection V2.v1i.yolov8/test/images/14_jpg.rf.b11ef8cda598675350f70f0bc1b4b199.jpg'
  );

  if (!fs.existsSync(imagePath)) {
    console.error(`Error: Test image not found at ${imagePath}`);
    process.exit(1);
  }

  console.log(`Reading test image: ${path.basename(imagePath)}`);
  const imageBuffer = fs.readFileSync(imagePath);
  const base64Image = `data:image/jpeg;base64,${imageBuffer.toString('base64')}`;

  // We send the request to the Vite dev server proxy at port 5173
  const targetUrl = 'http://localhost:5173/analyze';
  console.log(`Sending POST request to Vite Proxy: ${targetUrl}`);

  try {
    const response = await fetch(targetUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        image: base64Image,
        view: 'front',
      }),
    });

    console.log(`Response Status: ${response.status} ${response.statusText}`);

    if (!response.ok) {
      const errorText = await response.text();
      console.error(`Error Response Body: ${errorText}`);
      process.exit(1);
    }

    const data = await response.json();
    console.log('\n=== Analysis Success ===');
    console.log(`Decoded Text:        "${data.text}"`);
    console.log(`Cell Count:          ${data.cell_count}`);
    console.log(`Overall Confidence:  ${data.confidence}`);
    console.log(`View Detected:       ${data.view_detected}`);
    console.log(`Processing Time:     ${data.processing_time_ms}ms`);
    console.log(`Annotated Image:     ${data.annotated_image ? 'Present (Base64)' : 'Absent'}`);

    if (data.cell_count > 0 && data.text) {
      console.log('\n✓ Integration check passed successfully!');
    } else {
      console.warn('\n⚠️ Warning: No cells detected. Check image contrast/dimensions.');
    }
  } catch (err) {
    console.error(`\n✗ Connection failed: ${err.message}`);
    console.error('Make sure both the FastAPI server (port 8000) and Vite server (port 5173) are running.');
    process.exit(1);
  }
}

testIntegration();
