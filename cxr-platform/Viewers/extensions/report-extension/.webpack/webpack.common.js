const path = require('path');
const webpack = require('webpack');
const { merge } = require('webpack-merge');

const commonConfig = {
  module: {
    rules: [
      {
        test: /\.(ts|tsx|js|jsx)$/,
        exclude: /node_modules/,
        use: {
          loader: 'babel-loader',
          options: {
            presets: [
              '@babel/preset-env',
              '@babel/preset-react',
              '@babel/preset-typescript'
            ],
          },
        },
      },
    ],
  },
  resolve: {
    extensions: ['.tsx', '.ts', '.js', '.jsx'],
    modules: [path.resolve(__dirname, '../src'), 'node_modules'],
    mainFields: ['browser', 'module', 'main'],
    alias: {
      'src': path.resolve(__dirname, '../src'),
    }
  },
  stats: {
    modules: true,
    reasons: true,
    moduleTrace: true,
    errorDetails: true
  },
  externals: [
    {
      react: {
        root: 'React',
        commonjs2: 'react',
        commonjs: 'react',
        amd: 'react',
      },
      '@ohif/core': {
        root: '@ohif/core',
        commonjs2: '@ohif/core',
        commonjs: '@ohif/core',
        amd: '@ohif/core',
      },
    },
  ],
};
