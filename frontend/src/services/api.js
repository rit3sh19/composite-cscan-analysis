async function responseError(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const body = await response.json();
    return body.detail || body.error || `Request failed (${response.status}).`;
  }
  const text = await response.text();
  return text || `Request failed (${response.status}).`;
}

export async function getHealth() {
  const response = await fetch("/api/health");
  if (!response.ok) throw new Error(await responseError(response));
  return response.json();
}

export async function generateInspection(form, onStatus) {
  const body = new FormData();
  body.append("surface_image", form.surfaceImage);
  if (form.material.trim()) body.append("material", form.material.trim());
  if (form.thicknessMm) body.append("thickness_mm", String(form.thicknessMm));
  if (form.layup.trim()) body.append("layup", form.layup.trim());
  if (form.plies) body.append("plies", String(form.plies));
  body.append("component_id", form.componentId || "");
  if (form.inspectionDepthMm) {
    body.append("inspection_depth_mm", String(form.inspectionDepthMm));
  }
  body.append("grid_height", "100");
  body.append("grid_width", "55");

  const response = await fetch("/api/inspections/generate", {
    method: "POST",
    body,
  });
  if (!response.ok || !response.body) {
    throw new Error(await responseError(response));
  }

  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const result = await response.json();
    for (const statusEvent of result.events || []) onStatus(statusEvent);
    if (result.status !== "complete") {
      const failed = [...(result.events || [])].reverse().find(
        (statusEvent) => statusEvent.status === "failed" || statusEvent.status === "blocked",
      );
      throw new Error(failed?.error || "Prediction did not complete.");
    }
    return result;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;
  const statusEvents = [];
  function handleStatus(statusEvent) {
    statusEvents.push(statusEvent);
    onStatus(statusEvent);
    if (statusEvent.step === "complete") finalResult = statusEvent;
  }
  while (true) {
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const statusEvent = JSON.parse(line);
      handleStatus(statusEvent);
    }
  }
  if (buffer.trim()) {
    const statusEvent = JSON.parse(buffer);
    handleStatus(statusEvent);
  }
  if (!finalResult || finalResult.status !== "complete") {
    const failure = [...statusEvents].reverse().find(
      (statusEvent) => statusEvent.status === "failed" || statusEvent.status === "blocked",
    );
    throw new Error(finalResult?.error || failure?.error || "Prediction did not complete.");
  }
  return finalResult;
}

export async function listInspections() {
  const response = await fetch("/api/inspections");
  if (!response.ok) throw new Error(await responseError(response));
  return response.json();
}

export async function retryInspectionReport(inspectionId) {
  const response = await fetch(`/api/inspection/${encodeURIComponent(inspectionId)}/report`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(await responseError(response));
  return response.json();
}
