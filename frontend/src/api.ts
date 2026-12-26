import type {
  CachedVideoSummary,
  ExportResponse,
  ProcessJobStatus,
  ProcessVideoResponse,
} from './types';

async function requestJson<T>(input: RequestInfo, init?: RequestInit): Promise<T> {
  const res = await fetch(input, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data as T;
}

export function fetchCachedVideos(): Promise<{
  cache_dir: string;
  videos: CachedVideoSummary[];
}> {
  return requestJson('/api/cache');
}

async function pollProcessJob(
  jobId: string,
  onProgress?: (message: string) => void,
): Promise<ProcessVideoResponse> {
  while (true) {
    const job = await requestJson<ProcessJobStatus>(
      `/api/jobs/${encodeURIComponent(jobId)}`,
    );
    if (onProgress && job.message) {
      onProgress(job.message);
    }
    if (job.status === 'completed' && job.result) {
      return job.result;
    }
    if (job.status === 'failed') {
      throw new Error(job.error || job.message || 'Processing failed');
    }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
}

export async function processYouTubeUrl(
  url: string,
  forceRescan = false,
  onProgress?: (message: string) => void,
): Promise<ProcessVideoResponse> {
  const started = await requestJson<{ job_id: string; video_id: string; status: string }>(
    '/api/videos/process',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, force_rescan: forceRescan }),
    },
  );

  return pollProcessJob(started.job_id, onProgress);
}

export async function uploadAudioFile(
  file: File,
  forceRescan = false,
  onProgress?: (message: string) => void,
): Promise<ProcessVideoResponse> {
  const params = new URLSearchParams({
    filename: file.name,
    force_rescan: forceRescan ? 'true' : 'false',
  });
  const started = await requestJson<{ job_id: string; video_id: string; status: string }>(
    `/api/videos/upload?${params.toString()}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    },
  );

  return pollProcessJob(started.job_id, onProgress);
}

export function loadCachedVideo(videoId: string): Promise<ProcessVideoResponse> {
  return requestJson(`/api/videos/${encodeURIComponent(videoId)}`);
}

export function getSectionSliceUrl(
  videoId: string,
  start: number,
  end: number,
  source?: 'vocals' | 'original',
): string {
  const params = new URLSearchParams({
    start: start.toString(),
    end: end.toString(),
  });
  if (source) {
    params.set('source', source);
  }
  return `/api/videos/${encodeURIComponent(videoId)}/slice?${params.toString()}`;
}

export function reclusterVideo(
  videoId: string,
  similarityThreshold: number,
): Promise<ProcessVideoResponse> {
  return requestJson(`/api/videos/${encodeURIComponent(videoId)}/recluster`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ similarity_threshold: similarityThreshold }),
  });
}

export function mergeCharacters(
  videoId: string,
  sourceClusterId: number,
  targetClusterId: number,
): Promise<ProcessVideoResponse> {
  return requestJson(`/api/videos/${encodeURIComponent(videoId)}/merge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      source_cluster_id: sourceClusterId,
      target_cluster_id: targetClusterId,
    }),
  });
}

export interface ExportSelectionPayload {
  section_id: string;
  start: number;
  end: number;
  character_name: string;
  segment_name: string;
}

export function exportLabeledSamples(
  videoId: string,
  selections: ExportSelectionPayload[],
): Promise<ExportResponse> {
  return requestJson(`/api/videos/${encodeURIComponent(videoId)}/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ selections }),
  });
}
