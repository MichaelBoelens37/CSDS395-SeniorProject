<template>
  <Page actionBarHidden="true" class="page-root">
    <GridLayout rows="*, auto" class="app-shell">

      <VisionView
        row="0"
        :active="activeTab === 'vision'"
        :visibility="activeTab === 'vision' ? 'visible' : 'collapse'"
      />

      <ShopView
        row="0"
        :visibility="activeTab === 'shop' ? 'visible' : 'collapse'"
      />

      <HomeView
        row="0"
        :visibility="activeTab === 'home' ? 'visible' : 'collapse'"
      />

      <BottomNav
        row="1"
        :active-tab="activeTab"
        @change="changeTab"
      />

    </GridLayout>
  </Page>
</template>

<script setup lang="ts">
import { ref } from "nativescript-vue";

import BottomNav from "./components/BottomNav.vue";
import VisionView from "./views/VisionView.vue";
import ShopView from "./views/ShopView.vue";
import HomeView from "./views/HomeView.vue";

type AppTab = "vision" | "shop" | "home";

const activeTab = ref<AppTab>("vision");

function changeTab(tab: AppTab) {
  activeTab.value = tab;
}
</script>
