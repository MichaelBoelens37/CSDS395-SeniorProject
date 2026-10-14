<template>
  <GridLayout columns="*, *, *" class="bottom-nav">
    <StackLayout
      col="0"
      :class="tabClass('vision')"
      @tap="select('vision')"
    >
      <Label text="◉" class="nav-icon" />
      <Label text="Vision" class="nav-label" />
    </StackLayout>

    <StackLayout
      col="1"
      :class="tabClass('shop')"
      @tap="select('shop')"
    >
      <Label text="▣" class="nav-icon" />
      <Label text="Shop" class="nav-label" />
    </StackLayout>

    <StackLayout
      col="2"
      :class="tabClass('home')"
      @tap="select('home')"
    >
      <Label text="⌂" class="nav-icon" />
      <Label text="Home" class="nav-label" />
    </StackLayout>
  </GridLayout>
</template>

<script setup lang="ts">
export type AppTab = "vision" | "shop" | "home";

const props = defineProps<{
  activeTab: AppTab;
}>();

const emit = defineEmits<{
  change: [tab: AppTab];
}>();

function select(tab: AppTab) {
  emit("change", tab);
}

function tabClass(tab: AppTab) {
  return props.activeTab === tab ? "nav-item nav-item-active" : "nav-item";
}
</script>
