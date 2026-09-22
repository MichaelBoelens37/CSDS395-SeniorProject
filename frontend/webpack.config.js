const webpack = require('@nativescript/webpack');

module.exports = (env) => {
  webpack.init(env);

  // Lets you point the app at a different backend without editing code:
  //   ns run android --env.apiUrl=http://192.168.1.25:8000
  // Leave it off to use the emulator/simulator defaults in app/api/index.ts.
  webpack.chainWebpack((config) => {
    config.plugin('DefinePlugin').tap((args) => {
      Object.assign(args[0], {
        __API_URL__: JSON.stringify(env.apiUrl || ''),
      });
      return args;
    });
  });

  // Learn how to customize: https://docs.nativescript.org/webpack
  return webpack.resolveConfig();
};
