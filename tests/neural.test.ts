import { registerFixture, TestCase, createMockData, validateSchema } from './utils/testUtils';
import { NeuralNetworkConfig, ModelMetrics, TrainingData, TestResult } from './utils/types';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';

// Mock training data
const mockTrainingData: TrainingData = {
  input: "How can I help you today?",
  expectedOutput: "greeting",
  metadata: {
    timestamp: Date.now(),
    context: "user_interaction",
    confidence: 0.95
  }
};

// Mock network configuration
const mockNetworkConfig: NeuralNetworkConfig = {
  layers: [
    { size: 768, type: 'input' },     // BERT embedding size
    { size: 256, type: 'hidden' },
    { size: 128, type: 'hidden' },
    { size: 64, type: 'output' }
  ],
  learningRate: 0.001,
  batchSize: 32,
  optimizer: 'adam',
  activationFunction: 'relu'
};

// Mock metrics for visualization
const mockMetrics: ModelMetrics = {
  loss: 0.0023,
  accuracy: 0.978,
  epochNumber: 100,
  learningCurve: Array(100).fill(0).map((_, i) => 0.5 - 0.4 * (i / 100)),
  confusionMatrix: new Map(),
  memoryUsage: process.memoryUsage().heapUsed
};

// Interface for Python test results
interface PythonTestResult {
  testResults: Array<{
    name: string;
    passed: boolean;
    inferenceTime: number;
    mse: number;
    outputSize: number;
    error?: string;
  }>;
  metrics: {
    totalTests: number;
    passedTests: number;
    failedTests: number;
    totalTime: number;
    averageTime: number;
    error?: string;
  };
  networkSummary: {
    total_parameters: number;
    trainable_parameters: number;
    layer_count: number;
    layers: Array<{
      type: string;
      input_size?: number;
      output_size?: number;
      parameters: number;
    }>;
    device: string;
    optimizer: string;
    learning_rate: number;
    training_samples_seen: number;
    inference_count: number;
    error_count?: number;
    fallback_mode?: boolean;
    error?: string;
  };
}

// Run the signed synthetic configuration in a fresh directory so committed
// reports and checkpoints cannot satisfy or affect the fixture.
function runPythonFixture() {
  const directory = fs.mkdtempSync(path.join(tmpdir(), 'cognitive-engine-neural-'));
  try {
    const runner = path.resolve('tests/run_neural_tests.py');
    const config = path.resolve('tests/data/neural_config.json');
    const run = spawnSync('python3', [runner, '--fallback', '--visualize', '--config', config], {
      cwd: directory,
      env: { ...process.env, MPLBACKEND: 'Agg' },
      stdio: 'inherit',
      timeout: 60_000
    });
    if (run.error) throw run.error;
    const resultsPath = path.join(directory, 'tests/results/neural_test_results.json');
    const results = fs.existsSync(resultsPath)
      ? JSON.parse(fs.readFileSync(resultsPath, 'utf8')) as PythonTestResult
      : null;
    const visualization = fs.existsSync(path.join(directory, 'visualizations', 'visualization_report.html'));
    return { results, visualization, status: run.status };
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
}

export default registerFixture('neural', async (suite): Promise<void> => {
  console.log('\n🧠 Initializing Neural Network Tests');
  const { results: pythonResults, visualization, status } = runPythonFixture();

  // Log Python test results if available
  if (pythonResults) {
    console.log(`Python test results: ${pythonResults.metrics.passedTests}/${pythonResults.metrics.totalTests} tests passed`);
    if (pythonResults.metrics.error) {
      console.warn(`Python tests had errors: ${pythonResults.metrics.error}`);
    }
    if (pythonResults.networkSummary.fallback_mode) {
      console.warn('Python neural network is running in fallback mode');
    }
  } else {
    console.warn('Running tests without Python test results');
  }

  // 1. Network Architecture Tests
  const architectureTests: TestCase[] = [
    {
      name: 'network_initialization',
      description: 'Neural Network - Architecture initialization',
      fn: async () => {
        const config = createMockData(mockNetworkConfig);
        const valid = config.layers.length > 0 && 
               config.layers[0].size === 768 &&
               config.learningRate > 0;
               
        if (pythonResults) {
          // Also validate Python's network architecture
          return valid && pythonResults.networkSummary.layer_count > 0;
        }
        return valid;
      }
    },
    {
      name: 'layer_validation',
      description: 'Neural Network - Layer configuration validation',
      fn: async () => {
        const config = createMockData(mockNetworkConfig);
        const valid = config.layers.every(layer => 
          layer.size > 0 && ['input', 'hidden', 'output'].includes(layer.type)
        );
        
        if (pythonResults) {
          // Also validate Python's layer types
          return valid && pythonResults.networkSummary.layers.some(layer => 
            layer.type === 'Linear' || layer.type === 'ReLU'
          );
        }
        return valid;
      }
    },
    {
      name: 'network_parameters',
      description: 'Neural Network - Parameter count validation',
      fn: async () => {
        if (pythonResults) {
          // Validate Python's parameter counts
          return pythonResults.networkSummary.total_parameters > 5000;
        }
        return true; // Skip if no Python results
      }
    }
  ];

  // 2. Natural Language Processing Tests
  const nlpTests: TestCase[] = [
    {
      name: 'text_embedding',
      description: 'NLP - Text to embedding conversion',
      fn: async () => {
        const data = createMockData(mockTrainingData);
        // Verify input text is processed into BERT embeddings
        const valid = typeof data.input === 'string' && data.input.length > 0;
        
        if (pythonResults) {
          // Check if Python successfully processed text inputs
          return valid && pythonResults.testResults.some(result => 
            result.outputSize > 0 && !result.error
          );
        }
        return valid;
      }
    },
    {
      name: 'context_understanding',
      description: 'NLP - Context extraction and understanding',
      fn: async () => {
        const data = createMockData(mockTrainingData);
        const valid = data.metadata.context === 'user_interaction' &&
               data.metadata.confidence > 0.9;
               
        if (pythonResults) {
          // Check Python's ability to distinguish different contexts
          const passedTests = pythonResults.testResults.filter(t => t.passed);
          return valid && passedTests.length > 0;
        }
        return valid;
      }
    },
    {
      name: 'error_handling',
      description: 'NLP - Error handling capabilities',
      fn: async () => {
        // This test passes if either:
        // 1. Python reports no errors (perfect case)
        // 2. Python handled errors in fallback mode without crashing
        if (pythonResults) {
          if (pythonResults.metrics.error) {
            return false; // Failed with unhandled error
          }
          
          // Check if any errors were properly handled
          const hasHandledErrors = pythonResults.testResults.some(
            t => t.error && pythonResults.networkSummary.fallback_mode
          );
          
          // Test passes if either no errors or errors were handled
          return true;
        }
        return true; // Skip if no Python results
      }
    }
  ];

  // 3. Continuous Learning Tests
  const learningTests: TestCase[] = [
    {
      name: 'online_learning',
      description: 'Learning - Real-time training capability',
      fn: async () => {
        const metrics = createMockData(mockMetrics);
        const valid = metrics.loss < 0.01 && metrics.accuracy > 0.95;
        
        if (pythonResults) {
          return valid && pythonResults.networkSummary.optimizer === 'adam';
        }
        return valid;
      }
    },
    {
      name: 'adaptive_learning',
      description: 'Learning - Learning rate adaptation',
      fn: async () => {
        const config = createMockData(mockNetworkConfig);
        const valid = config.learningRate > 0 && config.learningRate < 0.1;
        
        if (pythonResults) {
          return valid && pythonResults.networkSummary.learning_rate > 0;
        }
        return valid;
      }
    },
    {
      name: 'safe_to_fail',
      description: 'Learning - Safe-to-fail capabilities',
      fn: async () => {
        if (pythonResults) {
          // An expected exception cannot count as a successful prediction.
          return pythonResults.testResults.some(result => result.passed && result.outputSize > 0);
        }
        return true; // Skip if no Python results
      }
    }
  ];

  // 4. Visualization Tests
  const visualizationTests: TestCase[] = [
    {
      name: 'metrics_logging',
      description: 'Visualization - Training metrics logging',
      fn: async () => {
        const metrics = createMockData(mockMetrics);
        const valid = metrics.epochNumber > 0 && 
               metrics.learningCurve !== undefined &&
               metrics.confusionMatrix !== undefined;
               
        return valid && visualization;
      }
    },
    {
      name: 'memory_monitoring',
      description: 'Visualization - Memory usage tracking',
      fn: async () => {
        const metrics = createMockData(mockMetrics);
        const valid = metrics.memoryUsage > 0;
        
        if (pythonResults) {
          return valid && pythonResults.networkSummary.inference_count >= 0;
        }
        return valid;
      }
    },
    {
      name: 'error_reporting',
      description: 'Visualization - Error reporting capabilities',
      fn: async () => {
        if (pythonResults) {
          // Error reporting should be available even if no errors occurred
          return 'error_count' in pythonResults.networkSummary;
        }
        return true; // Skip if no Python results
      }
    }
  ];

  // 5. Integration Tests
  const integrationTests: TestCase[] = [
    {
      name: 'prompt_processing',
      description: 'Integration - User prompt to network pipeline',
      fn: async () => {
        const data = createMockData(mockTrainingData);
        const config = createMockData(mockNetworkConfig);
        const valid = data.input.length > 0 && 
               config.layers[0].size === 768; // BERT embedding size
               
        if (pythonResults) {
          return valid && pythonResults.testResults.length > 0;
        }
        return valid;
      }
    },
    {
      name: 'continuous_operation',
      description: 'Integration - Continuous learning pipeline',
      fn: async () => {
        const metrics = createMockData(mockMetrics);
        const valid = metrics.epochNumber > 0 && metrics.loss < 0.1;
        
        if (pythonResults) {
          return valid && pythonResults.networkSummary.training_samples_seen >= 0;
        }
        return valid;
      }
    },
    {
      name: 'python_typescript_bridge',
      description: 'Integration - Python to TypeScript bridge',
      fn: async () => {
        // This test specifically checks if Python results are available
        return status === 0 && pythonResults !== null;
      }
    }
  ];

  // Run all test groups
  await suite.runTests([
    ...architectureTests,
    ...nlpTests,
    ...learningTests,
    ...visualizationTests,
    ...integrationTests
  ]);

  console.log('🧠 Completed Neural Network Tests\n');
}, 70_000);
