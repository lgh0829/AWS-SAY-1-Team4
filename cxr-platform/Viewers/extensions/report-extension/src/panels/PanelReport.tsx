import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { AnalysisResult } from '../types';

// OHIF 서비스 관련 디버그 정보를 출력하는 함수
function debugOHIFServices(servicesManager: any) {
  if (!servicesManager?.services) return;
  
  const services = servicesManager.services;
  
  // HangingProtocolService 디버그
  if (services.hangingProtocolService) {
    try {
      const activeStudy = services.hangingProtocolService.getActiveStudy();
      console.log('HangingProtocolService - Active Study:', activeStudy);
    } catch (e) {
      console.error('Error in HangingProtocolService:', e);
    }
  }

  // ViewportGridService 디버그
  if (services.viewportGridService) {
    try {
      const viewports = services.viewportGridService.getViewports();
      const activeViewportId = services.viewportGridService.getActiveViewportId();
      console.log('ViewportGridService:', {
        activeViewportId,
        viewports,
        viewportCount: Object.keys(viewports || {}).length
      });
    } catch (e) {
      console.error('Error in ViewportGridService:', e);
    }
  }

  // DisplaySetService 디버그
  if (services.displaySetService) {
    try {
      const displaySets = services.displaySetService.getActiveDisplaySets();
      console.log('DisplaySetService - Active Display Sets:', displaySets);
    } catch (e) {
      console.error('Error in DisplaySetService:', e);
    }
  }
}

interface ServicesManager {
  services: {
    displaySetService?: {
      getActiveDisplaySets: () => Array<{
        StudyInstanceUID: string;
      }>;
    };
    [key: string]: any;
  };
}

interface PanelReportProps {
  servicesManager: ServicesManager;
}

export default function PanelReport({ servicesManager }: PanelReportProps) {
  console.log('PanelReport props:', { servicesManager });

  const [reportText, setReportText] = useState('');
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [analysisHistory, setAnalysisHistory] = useState<AnalysisResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

    const API_BASE_URL = `http://${window.location.hostname}:8000/api/v1`;

  // 전체 분석 목록을 가져오는 함수
  const fetchAnalysisList = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/analysis/list`);
      setAnalysisHistory(response.data);
    } catch (err) {
      console.error('Failed to fetch analysis list:', err);
    }
  };

  useEffect(() => {
    const fetchAnalysis = async () => {
      try {
        setLoading(true);
        setError(null);

        if (!servicesManager || !servicesManager.services) {
          setError('servicesManager가 올바르게 전달되지 않았습니다.');
          return;
        }

        // 먼저 전체 목록을 가져옵니다
        const analysisList = await axios.get(`${API_BASE_URL}/analysis/list`);
        console.log('Received Analysis List:', analysisList.data);
        setAnalysisHistory(analysisList.data);

        // OHIF 디버그 정보 출력
        debugOHIFServices(servicesManager);

        let studyUID = null;
        
        // 1. HangingProtocolService에서 시도
        if (servicesManager.services.hangingProtocolService) {
          try {
            const activeStudy = servicesManager.services.hangingProtocolService.getActiveStudy();
            if (activeStudy?.StudyInstanceUID) {
              studyUID = activeStudy.StudyInstanceUID;
              console.log('Found Study UID from HangingProtocolService:', studyUID);
            }
          } catch (e) {
            console.warn('Error getting study from HangingProtocolService:', e);
          }
        }

        // 2. ViewportGridService에서 시도
        if (!studyUID && servicesManager.services.viewportGridService) {
          try {
            const viewportGridService = servicesManager.services.viewportGridService;
            const activeViewportId = viewportGridService.activeViewportId || viewportGridService.getActiveViewportId();
            const viewports = viewportGridService.getViewports();

            if (activeViewportId && viewports) {
              const activeViewport = viewports[activeViewportId];
              if (activeViewport?.StudyInstanceUID) {
                studyUID = activeViewport.StudyInstanceUID;
                console.log('Found Study UID from ViewportGridService:', studyUID);
              }
            }
          } catch (e) {
            console.warn('Error getting study from ViewportGridService:', e);
          }
        }

        // 3. DisplaySetService에서 시도
        if (!studyUID && servicesManager.services.displaySetService) {
          try {
            const displaySets = servicesManager.services.displaySetService.getActiveDisplaySets();
            if (displaySets?.[0]?.StudyInstanceUID) {
              studyUID = displaySets[0].StudyInstanceUID;
              console.log('Found Study UID from DisplaySetService:', studyUID);
            }
          } catch (e) {
            console.warn('Error getting study from DisplaySetService:', e);
          }
        }

        if (!studyUID) {
          console.error('Could not find Study UID');
          setError('Study information not available');
          return;
        }

        // 현재 Study의 분석 결과 찾기
        const matchingAnalysis = analysisList.data.find(
          (item: AnalysisResult) => item.study_uid === studyUID
        );

        if (matchingAnalysis) {
          console.log('Found matching analysis:', matchingAnalysis);
          setAnalysis(matchingAnalysis);
          if (matchingAnalysis.report_result?.report) {
            setReportText(matchingAnalysis.report_result.report);
          }
        } else {
          console.log('No analysis found for study:', studyUID);
          setError('No analysis found for this study');
        }
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : 'Failed to fetch analysis');
      } finally {
        setLoading(false);
      }
    };

    fetchAnalysis();
  }, [servicesManager]);

  const handleReportChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setReportText(e.target.value);
  };

  const handleSave = () => {
    console.log('Report saved:', reportText);
    alert('리포트가 저장되었습니다!');
  };

  return (
    <div className="flex flex-col h-full">
      <div className="p-4 pb-20 bg-black overflow-y-auto max-h-screen">
        <h3 className="text-white text-lg font-bold mb-4">AI Analysis Result</h3>
        
        {loading && (
          <div className="text-white mb-4">Loading...</div>
        )}

        {error && (
          <div className="text-red-500 mb-4">Error: {error}</div>
        )}

        {analysis && (
          <div className="mb-6 text-white">
            <div className="bg-gray-800 rounded p-4 mb-4">
              <h4 className="font-bold mb-2">Information</h4>
              <p><span className="font-bold">Study UID:</span> {analysis.study_uid}</p>
              <p><span className="font-bold">Study ID:</span> {analysis.study_id}</p>
              <p><span className="font-bold">Created Time:</span> {analysis.created_at}</p>
            </div>

            <div className="bg-gray-800 rounded p-4 mb-4">
              <h4 className="font-bold mb-2">Primary Findings</h4>
              <p>{analysis.content}</p>
            </div>

            <div className="bg-gray-800 rounded p-4 mb-4">
              <h4 className="font-bold mb-2">Details</h4>
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <p><span className="font-bold">Classification:</span> {analysis.metadata.label}</p>
                  <p><span className="font-bold">Confidence:</span> {(analysis.metadata.confidence * 100).toFixed(1)}%</p>
                  {analysis.metadata.quadrant_phrases && analysis.metadata.quadrant_phrases.length > 0 && (
                    <p><span className="font-bold">Lesion location:</span> {analysis.metadata.quadrant_phrases.join(', ')}</p>
                  )}
                </div>
                <div>
                  {analysis.metadata.lesion_ratio !== undefined && (
                    <p><span className="font-bold">Lesion ratio:</span> {(analysis.metadata.lesion_ratio * 100).toFixed(1)}%</p>
                  )}
                  {analysis.metadata.lesion_area !== undefined && (
                    <p><span className="font-bold">Lesion size:</span> {Math.round(analysis.metadata.lesion_area)} px²</p>
                  )}
                  {analysis.metadata.view && (
                    <p><span className="font-bold">View position:</span> {analysis.metadata.view}</p>
                  )}
                </div>
              </div>
            </div>

            {analysis.report_result && (
              <div className="bg-gray-800 rounded p-4 mb-4">
                <h4 className="font-bold mb-2">Findings</h4>
                <pre className="whitespace-pre-wrap">{analysis.report_result.report}</pre>
                {analysis.report_result.retrieval && (
                  <div className="mt-4">
                    <p className="font-bold">Reference:</p>
                    {analysis.report_result.retrieval.source && (
                      <p>Source: {analysis.report_result.retrieval.source}</p>
                    )}
                    {analysis.report_result.retrieval.info && (
                      <p>Information: {analysis.report_result.retrieval.info}</p>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-col gap-3 mb-8">
          <h3 className="text-white text-lg font-bold">Report</h3>
          <textarea
            value={reportText}
            onChange={handleReportChange}
            placeholder="Enter additional observations or comments..."
            className="w-full h-64 bg-black border border-gray-600 rounded p-2 text-white"
            style={{ resize: 'vertical' }}
          />
          <div className="sticky bottom-4">
            <button
              onClick={handleSave}
              className="bg-blue-500 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded w-full"
            >
              Save
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
