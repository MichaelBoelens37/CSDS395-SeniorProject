import { NativeScriptConfig } from '@nativescript/core';

export default {
  id: 'edu.case.csds395.capstone',
  appPath: 'app',
  appResourcesPath: 'App_Resources',
  android: {
    v8Flags: '--expose_gc',
    markingMode: 'none',
  },
} as NativeScriptConfig;
