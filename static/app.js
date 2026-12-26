const say = (t, type = "info") =>
  $("#msg").attr("class", "alert alert-" + type).text(t);

const fail = x => {
  const detail = x.responseJSON?.detail;
  const message = typeof detail === "string"
    ? detail
    : (detail?.message || (Array.isArray(detail?.details) ? detail.details.join(" ") : null))
      || (x.status === 0
        ? "Server is not running. Start it with: uvicorn app:app --reload"
        : "Request failed.");
  say(message, "danger");
};

const post = (url, data) => $.ajax({
  url, method: "POST", data, processData: false, contentType: false
}).fail(fail);

function draw(cv, src, w, h, res) {
  if (!w || !h) return;
  cv.width = w;
  cv.height = h;
  const c = cv.getContext("2d");
  c.drawImage(src, 0, 0, w, h);
  c.lineWidth = Math.max(2, w / 300);
  c.font = Math.max(16, w / 35) + "px sans-serif";

  (res.faces || []).forEach(f => {
    const [x, y, bw, bh] = f.box;
    c.strokeStyle = c.fillStyle = f.known ? "#22c55e" : "#ef4444";
    c.strokeRect(x, y, bw, bh);
    c.fillText(
      f.name + (f.distance == null ? "" : ` (${f.distance.toFixed(2)})`),
      x, y > 22 ? y - 6 : y + bh + 20
    );
  });
}

const summary = r => (r.faces || []).length
  ? r.faces.map(f => f.name).join(", ") + ` | ${r.ms} ms`
  : "No face found in this picture.";

// Image recognition
let imageObjectUrl = null;
$("#image").on("change", function () {
  const file = this.files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  say("Processing image...");
  post("/image", data).done(res => {
    const img = new Image();
    img.onload = () => {
      draw($("#imgView")[0], img, img.width, img.height, res);
      $("#imgInfo").text(summary(res));
      say(res.faces.length ? "Image processed." : "No face detected.", res.faces.length ? "success" : "warning");
      if (imageObjectUrl) URL.revokeObjectURL(imageObjectUrl);
    };
    imageObjectUrl = URL.createObjectURL(file);
    img.src = imageObjectUrl;
  });
  this.value = "";
});

// Video upload and playback
$("#video").on("change", function () {
  const file = this.files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  say("Uploading video...");
  post("/video", data).done(r => {
    $("#stream").attr("src", `/video/${encodeURIComponent(r.id)}?every=${$("#every").val()}`);
    say("Video uploaded. Recognition stream started.", "success");
  });
  this.value = "";
});

// Live webcam
const cam = document.createElement("video");
const grab = document.createElement("canvas");
cam.autoplay = true;
cam.playsInline = true;
cam.muted = true;

let ws = null;
let stream = null;
let sendTimer = null;
let lastFrameTime = performance.now();

function sendFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (!cam.videoWidth || !cam.videoHeight) {
    sendTimer = setTimeout(sendFrame, 100);
    return;
  }

  grab.width = cam.videoWidth;
  grab.height = cam.videoHeight;
  grab.getContext("2d").drawImage(cam, 0, 0, grab.width, grab.height);

  grab.toBlob(blob => {
    if (blob && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(blob);
    }
  }, "image/jpeg", 0.8);
}

function stop() {
  if (sendTimer) clearTimeout(sendTimer);
  sendTimer = null;
  if (ws) {
    ws.onclose = null;
    ws.close();
  }
  ws = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  cam.pause();
  cam.srcObject = null;
}

$("#start").on("click", async () => {
  stop();
  if (!navigator.mediaDevices?.getUserMedia) {
    return say("Camera access requires HTTPS or localhost in a supported browser.", "danger");
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    cam.srcObject = stream;
    await cam.play();

    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${protocol}//${location.host}/ws?every=${$("#every").val()}`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      say("Camera running.", "success");
      sendFrame();
    };
    ws.onerror = () => say("WebSocket connection failed. Check that the server is running.", "danger");
    ws.onmessage = event => {
      const result = JSON.parse(event.data);
      const now = performance.now();
      draw($("#camView")[0], grab, grab.width, grab.height, result);
      const fps = 1000 / Math.max(1, now - lastFrameTime);
      $("#camInfo").text(`${fps.toFixed(1)} FPS | ${result.ms} ms | ${summary(result)}`);
      lastFrameTime = now;
      sendTimer = setTimeout(sendFrame, 80);
    };
    ws.onclose = () => {
      if (stream) say("Camera connection closed.");
    };
  } catch (error) {
    stop();
    say("Camera blocked or unavailable. Allow camera access and use HTTPS or localhost.", "danger");
  }
});

$("#stop").on("click", () => {
  stop();
  say("Camera stopped.");
});

// Enrolment
let pending = [];
let enrolStream = null;
let thumbnailURLs = [];

function thumbs() {
  thumbnailURLs.forEach(url => URL.revokeObjectURL(url));
  thumbnailURLs = [];
  $("#thumbs").empty();

  pending.forEach(file => {
    const url = URL.createObjectURL(file);
    thumbnailURLs.push(url);
    $("<img>").attr("src", url).attr("alt", "Selected enrolment photo").appendTo("#thumbs");
  });
}

function closeEnrolCamera() {
  if (enrolStream) enrolStream.getTracks().forEach(track => track.stop());
  enrolStream = null;
  const video = $("#enrolCam")[0];
  video.pause();
  video.srcObject = null;
  $("#enrolCam").hide();
}

$("#photos").on("change", function () {
  pending.push(...Array.from(this.files || []));
  this.value = "";
  thumbs();
});

$("#openCam").on("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    return say("Camera access requires HTTPS or localhost.", "danger");
  }
  closeEnrolCamera();
  try {
    enrolStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    const video = $("#enrolCam")[0];
    video.srcObject = enrolStream;
    $("#enrolCam").show();
    await video.play();
  } catch {
    closeEnrolCamera();
    say("Camera blocked or unavailable.", "danger");
  }
});

$("#snap").on("click", () => {
  const video = $("#enrolCam")[0];
  if (!enrolStream || !video.videoWidth || !video.videoHeight) {
    return say("Open the enrolment camera and wait for the preview first.", "warning");
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(blob => {
    if (blob) {
      pending.push(new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" }));
      thumbs();
    }
  }, "image/jpeg", 0.9);
});

$("#closeEnrolCam").on("click", () => {
  closeEnrolCamera();
  say("Enrolment camera closed.");
});

$("#clearPhotos").on("click", () => {
  pending = [];
  thumbs();
  say("Selected photos cleared.");
});

$("#enrol").on("click", () => {
  const name = $("#name").val().trim();
  if (!name || !pending.length) {
    return say("Enter a name and add at least one photo.", "warning");
  }
  const data = new FormData();
  data.append("name", name);
  pending.forEach((file, index) => data.append("files", file, file.name || `photo-${index}.jpg`));

  $("#enrol").prop("disabled", true).text("Enrolling...");
  post("/enrol", data).done(result => {
    const details = result.details?.length ? ` Details: ${result.details.join(" ")}` : "";
    say(`${result.name}: ${result.added} added, ${result.skipped} skipped, ${result.total} stored.${details}`,
      result.skipped ? "warning" : "success");
    pending = [];
    thumbs();
    $("#name").val("");
    loadGallery();
  }).always(() => $("#enrol").prop("disabled", false).text("Enrol person"));
});

function loadGallery() {
  $.getJSON("/gallery").done(gallery => {
    $("#gallery").empty();
    const names = Object.keys(gallery);
    if (!names.length) {
      $("#gallery").append($("<li class='list-group-item text-muted'>").text("No enrolled people yet."));
      return;
    }
    $.each(gallery, (name, count) => {
      const item = $("<li class='list-group-item d-flex justify-content-between align-items-center'>")
        .text(`${name} (${count} photos)`);
      $("<button type='button' class='btn btn-sm btn-outline-danger'>Remove</button>")
        .on("click", () => {
          if (!confirm(`Remove ${name} from the gallery?`)) return;
          $.ajax({
            url: "/gallery/" + encodeURIComponent(name),
            method: "DELETE"
          }).done(() => {
            say(`${name} removed from the gallery.`, "success");
            loadGallery();
          }).fail(fail);
        }).appendTo(item);
      item.appendTo("#gallery");
    });
  }).fail(fail);
}

$(window).on("beforeunload", () => {
  stop();
  closeEnrolCamera();
  thumbnailURLs.forEach(url => URL.revokeObjectURL(url));
});

loadGallery();
