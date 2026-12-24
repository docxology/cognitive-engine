import { registerFixture, TestCase } from './utils/testUtils';
import * as path from 'node:path';
import { spawnSync } from 'node:child_process';

interface PythonBridgeResult {
  memory: {
    id_is_string: boolean;
    persisted: boolean;
    reloaded_keys: string[];
    exposes_delete: boolean;
  };
  llm: {
    default_error: string | null;
    injected: {
      input: string;
      completion: string;
    };
  };
}

function runPythonBridge(): PythonBridgeResult {
  const run = spawnSync('python3', [path.resolve('tests/python_bridge.py')], {
    cwd: path.resolve('.'),
    encoding: 'utf8',
    timeout: 30_000
  });
  if (run.error) throw run.error;
  if (run.status !== 0) {
    throw new Error(`Python bridge exited with ${run.status}: ${run.stderr}`);
  }
  return JSON.parse(run.stdout) as PythonBridgeResult;
}

export default registerFixture('python-bridge', async (suite): Promise<void> => {
  const result = runPythonBridge();

  const bridgeTests: TestCase[] = [
    {
      name: 'memory_storage_contract',
      description: 'Python MemoryStorage persists and reloads memories',
      fn: () => result.memory.id_is_string &&
        result.memory.persisted &&
        result.memory.exposes_delete &&
        result.memory.reloaded_keys.includes('key')
    },
    {
      name: 'llm_requires_client',
      description: 'Python LLMInterface rejects an unconfigured default client',
      fn: () => result.llm.default_error === 'LLMConfigurationError'
    },
    {
      name: 'llm_uses_injected_client',
      description: 'Python LLMInterface returns the injected client response',
      fn: () => result.llm.injected.input === 'probe' &&
        result.llm.injected.completion === 'client response'
    }
  ];

  await suite.runTests(bridgeTests);
});
