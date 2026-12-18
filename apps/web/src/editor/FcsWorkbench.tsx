import React, { useEffect, useRef, useState } from 'react';
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands';
import { javascript } from '@codemirror/lang-javascript';
import { bracketMatching, indentOnInput } from '@codemirror/language';
import { EditorState } from '@codemirror/state';
import { oneDark } from '@codemirror/theme-one-dark';
import { EditorView, highlightActiveLine, keymap, lineNumbers } from '@codemirror/view';
import { FCS_TEMPLATES, type FcsTemplatePreset } from '../worker/fcsTemplates.js';
import type { HotReloadReport } from '../worker/simClient.js';

export interface FcsWorkbenchProps {
  readonly active: boolean;
  readonly lastReport: HotReloadReport | null;
  readonly watchdogRecoveryCount: number;
  readonly lastSnapshotSimSec: number;
  readonly onHotReload: (code: string, label: string) => void;
  readonly onResetBaseline: () => void;
}

const editorThemeOverrides = EditorView.theme({
  '&': {
    height: '100%',
    fontSize: '11.5px',
    backgroundColor: '#060b0f',
    color: '#d4e2ec'
  },
  '.cm-scroller': {
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
    overflow: 'auto'
  },
  '.cm-content': {
    caretColor: '#39ff88'
  },
  '.cm-cursor, .cm-dropCursor': {
    borderLeftColor: '#39ff88'
  },
  '.cm-activeLine': {
    backgroundColor: 'rgba(57, 255, 136, 0.06)'
  },
  '.cm-selectionBackground, &.cm-focused .cm-selectionBackground': {
    backgroundColor: 'rgba(76, 201, 232, 0.24)'
  },
  '.cm-gutters': {
    backgroundColor: '#090f15',
    borderRight: '1px solid rgba(116, 140, 160, 0.24)',
    color: '#5f7486'
  },
  '.cm-activeLineGutter': {
    backgroundColor: 'rgba(57, 255, 136, 0.1)',
    color: '#39ff88'
  }
});

export const FcsWorkbench: React.FC<FcsWorkbenchProps> = ({
  active,
  lastReport,
  watchdogRecoveryCount,
  lastSnapshotSimSec,
  onHotReload,
  onResetBaseline
}) => {
  const editorHostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>(FCS_TEMPLATES[1]!.id);
  const codeRef = useRef<string>(FCS_TEMPLATES[1]!.code);

  useEffect(() => {
    const host = editorHostRef.current;
    if (!host) return;

    const state = EditorState.create({
      doc: codeRef.current,
      extensions: [
        lineNumbers(),
        highlightActiveLine(),
        history(),
        bracketMatching(),
        indentOnInput(),
        keymap.of([...defaultKeymap, ...historyKeymap]),
        javascript({ typescript: true }),
        oneDark,
        editorThemeOverrides,
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            codeRef.current = update.state.doc.toString();
          }
        })
      ]
    });

    const view = new EditorView({ state, parent: host });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, []);

  const applyTemplate = (preset: FcsTemplatePreset) => {
    setSelectedTemplateId(preset.id);
    codeRef.current = preset.code;
    const view = viewRef.current;
    if (view) {
      view.dispatch({
        changes: {
          from: 0,
          to: view.state.doc.length,
          insert: preset.code
        }
      });
    }
  };

  const handleCompileAndInject = () => {
    const preset = FCS_TEMPLATES.find((t) => t.id === selectedTemplateId);
    const currentCode = viewRef.current ? viewRef.current.state.doc.toString() : codeRef.current;
    onHotReload(currentCode, preset?.name ?? '自定义飞控脚本');
  };

  const handleTriggerWatchdogTest = () => {
    const hangPreset = FCS_TEMPLATES.find((t) => t.id === 'watchdog_hang');
    if (!hangPreset) return;
    applyTemplate(hangPreset);
    onHotReload(hangPreset.code, hangPreset.name);
  };

  return (
    <div className="workbench-pane" data-testid="fcs-workbench">
      <div className="workbench-header">
        <div className="workbench-title-row">
          <span className="panel-section-title">100Hz 飞控热重载沙盒</span>
          <span className={`status-pill ${active ? 'status-pill-cyan' : 'status-pill-emerald'}`}>
            {active ? 'CUSTOM FCS' : 'BASELINE'}
          </span>
        </div>
        <div className="template-strip">
          {FCS_TEMPLATES.map((preset) => (
            <button
              key={preset.id}
              type="button"
              data-testid={`fcs-tpl-${preset.id}`}
              className={`tpl-btn ${selectedTemplateId === preset.id ? 'is-selected' : ''} ${
                preset.id === 'watchdog_hang' ? 'tpl-btn-danger' : ''
              }`}
              onClick={() => applyTemplate(preset)}
              title={preset.description}
            >
              <span className="tpl-badge">{preset.badge}</span>
              <span>{preset.name.split('（')[0]}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="cm-host" ref={editorHostRef} />

      <div className="workbench-actions">
        <button
          type="button"
          className="btn-primary"
          data-testid="btn-hot-reload"
          onClick={handleCompileAndInject}
        >
          热重载并注入
        </button>
        <button
          type="button"
          className="btn-ghost"
          data-testid="btn-reset-fcs"
          onClick={onResetBaseline}
        >
          回退标杆
        </button>
        <button
          type="button"
          className="btn-danger"
          data-testid="btn-watchdog-test"
          onClick={handleTriggerWatchdogTest}
          title="立即注入 while(true){} 验证看门狗秒杀卡死 Worker 与 1Hz 快照恢复"
        >
          死循环压测
        </button>
      </div>

      <div className="workbench-diagnostics" data-testid="fcs-diagnostics">
        <div className="diag-meta-row">
          <span>1Hz 快照：{lastSnapshotSimSec.toFixed(1)} s</span>
          <span>看门狗恢复：{watchdogRecoveryCount}</span>
        </div>
        {lastReport ? (
          lastReport.ok ? (
            <div className="diag-box diag-ok">
              {lastReport.active
                ? `已热重载「${lastReport.label ?? '自定义飞控'}」（sucrase ${lastReport.compileMs.toFixed(2)} ms）`
                : '已切换回内置标杆 100Hz 矢量飞控。'}
            </div>
          ) : (
            <div className="diag-box diag-err">
              <strong>
                诊断错误
                {typeof lastReport.line === 'number'
                  ? `（第 ${lastReport.line} 行${typeof lastReport.column === 'number' ? `, 第 ${lastReport.column} 列` : ''}）`
                  : ''}
                ：
              </strong>
              <span>{lastReport.error}</span>
            </div>
          )
        ) : (
          <div className="diag-box diag-neutral">
            编辑 TS/JS 控制律后点击“热重载并注入”，无需重置飞行状态即可实时对比 MFD 示波器响应。
          </div>
        )}
      </div>
    </div>
  );
};

export default FcsWorkbench;
