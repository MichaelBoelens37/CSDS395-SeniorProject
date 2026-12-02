<template>
  <div class="app-shell">
    <AppHeader :title="activeTab === 'scan' ? 'Scan' : 'Home'" />

    <main class="screen">
      <!-- v-show keeps the Scan screen's photo and results when switching tabs. -->
      <ScanView v-show="activeTab === 'scan'" :active="activeTab === 'scan'" />
      <HomeView v-show="activeTab === 'home'" :active="activeTab === 'home'" />
    </main>

    <BottomNav :active-tab="activeTab" @change="changeTab" />
  </div>
</template>

<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import AppHeader from './components/AppHeader.vue'
import BottomNav, { type AppTab } from './components/BottomNav.vue'
import HomeView from './views/HomeView.vue'
import ScanView from './views/ScanView.vue'

// The tab lives in the URL (#scan / #home), so reloading or sharing a link keeps it.
function tabFromHash(): AppTab {
  return window.location.hash === '#home' ? 'home' : 'scan'
}

const activeTab = ref<AppTab>(tabFromHash())

function changeTab(tab: AppTab) {
  activeTab.value = tab
  history.replaceState(null, '', `#${tab}`)
  window.scrollTo(0, 0)
}

function onHashChange() {
  activeTab.value = tabFromHash()
}

window.addEventListener('hashchange', onHashChange)
onBeforeUnmount(() => window.removeEventListener('hashchange', onHashChange))
</script>
