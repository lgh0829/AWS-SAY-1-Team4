export interface AnalysisMetadata {
  label: string;
  confidence: number;
  class_probs?: {
    normal?: number;
    pneumonia?: number;
    abnormal?: number;
  };
  view?: string;
  quadrants?: string[];
  quadrant_phrases?: string[];
  qconf?: number;
  lesion_area?: number;
  lung_area?: number;
  lesion_ratio?: number;
}

export interface ReportResult {
  report: string;
  retrieval?: {
    source?: string;
    info?: string;
    query?: string;
    filter?: {
      andAll?: Array<{
        equals?: {
          key: string;
          value: string;
        };
        in?: {
          key: string;
          value: string[];
        };
      }>;
    };
    sources?: Array<{
      index: number;
      uri: string;
    }>;
  };
}

export interface AnalysisResult {
  study_uid: string;
  study_id: string;
  content: string;
  metadata: AnalysisMetadata;
  report_result?: ReportResult;
  created_at?: string;
}
