export interface VideoMetadata {
  video_id: string;
  source_type?: 'youtube' | 'local';
  title: string;
  uploader: string;
  duration: number;
  webpage_url: string;
  source_file: string;
  initial_audio: string;
  downloaded_at: string;
  cached: boolean;
}

export interface DetectedCharacter {
  cluster_id: number;
  default_label: string;
  segment_count: number;
  total_speech_seconds: number;
  sample_duration: number;
  sample_file: string;
  sample_url: string;
}

export interface IsolatedSection {
  section_id: string;
  cluster_id: number;
  cluster_label: string;
  start: number;
  end: number;
  duration: number;
  start_tc: string;
  end_tc: string;
}

export interface ScanResult {
  video_id: string;
  embedding_backend?: string;
  has_vocals?: boolean;
  similarity_threshold?: number;
  similarity_presets?: { loose: number; balanced: number; strict: number };
  slider_min?: number;
  slider_max?: number;
  characters: DetectedCharacter[];
  sections: IsolatedSection[];
  scanned_at: string;
}

export interface ProcessVideoResponse {
  metadata: VideoMetadata;
  scan: ScanResult;
}

export interface SectionLabelDraft {
  selected: boolean;
  character_name: string;
  segment_name: string;
  trim_start: number;
  trim_end: number;
}

export interface ProcessJobStatus {
  job_id: string;
  video_id: string;
  status:
    | 'queued'
    | 'downloading'
    | 'converting'
    | 'scanning'
    | 'separating'
    | 'vad'
    | 'embedding'
    | 'clustering'
    | 'completed'
    | 'failed';
  message: string;
  result: ProcessVideoResponse | null;
  error: string | null;
}

export interface ExportedFile {
  character_name: string;
  segment_name: string;
  filename: string;
  relative_path: string;
  absolute_path: string;
  url: string;
  duration: number;
  size_bytes: number;
}

export interface ExportResponse {
  video_id: string;
  cache_folder: string;
  exported_count: number;
  files: ExportedFile[];
}

export interface CachedVideoSummary extends VideoMetadata {
  extracted_characters: Record<
    string,
    Array<{ filename: string; url: string; size_bytes: number }>
  >;
}
