let video = document.getElementById("video");
let captureBtn = document.getElementById("captureBtn");
let rollInput = document.getElementById("roll_no");
let resultBox = document.getElementById("resultBox");

// Start webcam
navigator.mediaDevices.getUserMedia({ video: true })
  .then(stream => video.srcObject = stream)
  .catch(err => alert("Camera access denied: " + err));

captureBtn.onclick = () => {
  let roll = rollInput.value.trim();
  if (!roll) {
    alert("Enter Roll Number");
    return;
  }

  let canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  let ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(blob => {
    let form = new FormData();
    form.append("roll_no", roll);
    form.append("image", blob, "live.jpg");

    fetch("/compare_live_face", {
      method: "POST",
      body: form
    })
    .then(r => r.json())
    .then(data => {
      if (data.error) {
        resultBox.innerHTML = "❌ " + data.error;
        return;
      }

      if (data.match) {
        resultBox.innerHTML = "<span style='color:green;font-weight:bold;'>✔ Face Match Successful</span>";
      } else {
        resultBox.innerHTML = "<span style='color:red;font-weight:bold;'>❌ Face Not Matched</span>";
      }
    })
    .catch(err => resultBox.innerHTML = "Error: " + err);
  }, "image/jpeg");
};
