package com.phonetopc.stream

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.pm.ActivityInfo
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.hardware.display.DisplayManager
import android.hardware.camera2.CameraCharacteristics
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.util.Log
import android.util.Range
import android.view.OrientationEventListener
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.LinearLayout
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.core.widget.doAfterTextChanged
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.phonetopc.stream.databinding.ActivityMainBinding
import com.phonetopc.stream.databinding.PowerOffBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import com.google.android.material.button.MaterialButton
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs

/**
 * Single-screen app: connects to the PC, captures (or plays test media) and paints
 * the tracked boxes that come back over UDP.
 *
 * Flow
 * ----
 *   setup panel (code shown by the PC once, or an IP) -> PcLink finds the PC
 *     -> Connect: UdpClient.start() -> FrameEncoder.start() -> CameraX bind
 *        (or MediaTestSource: videos/photos from the app folder)
 *     -> HUD + overlay live until Disconnect / app close
 *
 * Turning the phone (or changing the language) loads the screen anew with [inflate];
 * the connection to the PC stays, only the camera is bound again in its new shape.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "MainActivity"
        // Same order as server/i18n.py LANGS / NAMES.
        private val LANG_TAGS = listOf("tr", "en", "zh", "hi", "es", "fr", "ar", "bn", "pt", "ru",
            "ur", "id", "de", "ja", "ko", "vi", "it", "fa", "pl", "th")
        private val LANG_NAMES = listOf("Türkçe", "English", "中文", "हिन्दी", "Español", "Français",
            "العربية", "বাংলা", "Português", "Русский", "اردو", "Bahasa Indonesia", "Deutsch", "日本語",
            "한국어", "Tiếng Việt", "Italiano", "فارسی", "Polski", "ไทย")
        private const val PREFS = "phonetopc_prefs"
        private const val KEY_IP = "pc_ip"
        private const val KEY_PAIR = "pair_key"
        private const val KEY_PC_NAME = "pc_name"

        /** No box packet for this long on a direct connection: look for the PC again. */
        private const val RELINK_MS = 6000L
        private const val KEY_TEST_VIEW = "use_test_view"
        private const val KEY_ORIENTATION = "orientation"     // 0 = as held, 1 = upright, 2 = sideways
        private const val KEY_PANEL_HIDDEN = "panel_hidden"   // upright: only the status line is left
        private const val KEY_WALKING = "walking"
        private const val KEY_GPS = "gps"
        private const val KEY_NIGHT = "night"
        private const val PEOPLE_WAIT_NS = 12_000_000_000L      // the PC loads its models first
        private const val GPS_FRESH_NS = 3_000_000_000L       // older than this: no speed (tunnel)
        private const val DEFAULT_PORT = 9999

        /** Analysis size (longer side); the encoder crops it to the screen aspect and sends it in colour. */
        private const val ANALYSIS_LONG = 960

        /** The on-screen preview is sharper: same shape, more pixels. */
        private const val PREVIEW_LONG = 1920

        /** While a video is recorded; with the sharp one the GPU manages 27 instead of 30 pictures a second. */
        private const val PREVIEW_LONG_VIDEO = 1280

        /** Highest capture rate worth asking for; the camera's own list decides. */
        private const val MAX_FPS = 60

        /** Night mode asks for pictures this much brighter (1 = twice the light). */
        private const val NIGHT_EV = 1f

        private const val COLOR_LIVE = 0xFF34D399.toInt()
        private const val COLOR_WAIT = 0xFFFBBF24.toInt()
        private const val COLOR_OFF = 0xFF6B7280.toInt()
        private const val COLOR_ERROR = 0xFFF87171.toInt()
    }

    @Volatile
    private lateinit var binding: ActivityMainBinding
    private lateinit var prefs: SharedPreferences

    private var client: UdpClient? = null
    @Volatile
    private var encoder: FrameEncoder? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var pendingTarget: Target? = null
    private var link: PcLink? = null           // searching for the PC right now
    private var direct = false                 // current session came from PcLink
    private var sessionStartNanos = 0L
    private var cameraBound = false
    private var previewForVideo = false
    private var preview: Preview? = null
    private var analysis: ImageAnalysis? = null
    /** Frames sent before the phone was turned have another shape: their boxes are not drawn. */
    @Volatile
    private var firstFrame = 0
    private var turnedByHand = 0               // rotate button pressed: hold this until the phone follows
    private var mediaSource: MediaTestSource? = null
    private var focal = 0.75f                  // focal length / longer side of the picture
    private var gpsSpeed = 0f                  // m/s
    private var gpsNanos = 0L                  // when it came, 0 = never
    private var gpsAdvised = false             // the advice to turn GPS on is given once per start

    /** Where to connect: a typed IP (Tailscale, LAN), a pairing code, or (both null) the paired PC. */
    private data class Target(val ip: String? = null, val code: String? = null)

    @Volatile
    private var connected = false

    // HUD bookkeeping (main thread only).
    private var endpointLabel = ""
    private var windowStartNanos = 0L
    private var replyBase = 0
    private var detBase = 0
    private var encBase = 0
    private var replyFps = 0f
    private var detFps = 0f
    private var encFps = 0f

    private val analysisExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "camera-analysis").apply { priority = Thread.NORM_PRIORITY + 2 }
    }

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        val target = pendingTarget
        pendingTarget = null
        if (granted) {
            if (target != null) startStreaming(target)
        } else {
            toast(getString(R.string.camera_denied))
            showSetupPanel()
            // Refused for good: Android does not ask again, only its settings page can change it.
            if (!shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) startActivity(
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, android.net.Uri.fromParts("package", packageName, null)))
        }
    }

    private val gpsPermission = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted -> if (granted[Manifest.permission.ACCESS_FINE_LOCATION] == true) setGps(true) }

    // ------------------------------------------------------------------
    // Video
    // ------------------------------------------------------------------

    private val recorder by lazy {
        VideoRecorder(this, { seconds ->
            binding.recordTime.text = String.format(Locale.US, "● %d:%02d", seconds / 60, seconds % 60)
        }) { saved ->
            toast(getString(if (saved) R.string.video_saved else R.string.video_failed))
            val provider = cameraProvider
            if (!isDestroyed) {
                if (provider != null && cameraBound && previewForVideo) attachCamera(provider)     // sharp again
                showRecording()
            }
        }
    }

    /** Android 8/9 ask before anything is written to the gallery. */
    private val galleryPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) toggleRecording() else toast(getString(R.string.video_failed)) }

    private fun toggleRecording() {
        val provider = cameraProvider ?: return
        if (recorder.active) {
            recorder.stop()
        } else if (Build.VERSION.SDK_INT < 29 &&
            checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            galleryPermission.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        } else if (cameraBound) {
            binding.recordTime.text = "● 0:00"
            attachCamera(provider, forVideo = true)
            if (cameraBound) recorder.start(provider, this, sideways, preview?.targetRotation ?: 0, bestFpsRange(provider))
        }
        showRecording()
    }

    /** Record button, time and the screen's shape: a video cannot be turned half way. */
    private fun showRecording() {
        val on = recorder.active
        binding.recordButton.isVisible = cameraBound && (sideways || binding.topButtons.isVisible)
        binding.recordButton.isEnabled = on || !recorder.busy
        binding.nightButton.isVisible = cameraBound && binding.topButtons.isVisible
        binding.nightButton.isEnabled = !on          // the camera cannot change its rate half way
        binding.recordButton.setIconResource(if (on) R.drawable.ic_stop else R.drawable.ic_record)
        binding.recordButton.contentDescription = getString(if (on) R.string.video_stop else R.string.video_start)
        binding.recordTime.isVisible = on
        binding.rotateButton.isEnabled = !on
        binding.rotateButton.alpha = if (on) 0.4f else 1f
        binding.overlayView.recorder = if (on) recorder else null
        requestedOrientation = if (on) ActivityInfo.SCREEN_ORIENTATION_LOCKED else wantedOrientation()
    }

    // ------------------------------------------------------------------
    // Driving / on foot, GPS
    // ------------------------------------------------------------------

    private val walking get() = prefs.getBoolean(KEY_WALKING, false)
    private val gpsWanted get() = prefs.getBoolean(KEY_GPS, false) && !walking

    private val gpsListener = object : LocationListener {
        override fun onLocationChanged(location: Location) {
            if (!location.hasSpeed()) return
            gpsSpeed = if (location.speed < 0.7f) 0f else location.speed      // standing still wobbles
            gpsNanos = System.nanoTime()
            showSpeed()
        }

        // Android < 11 calls these and has no defaults for them.
        override fun onProviderEnabled(provider: String) = Unit
        override fun onProviderDisabled(provider: String) = Unit
        @Deprecated("Android < 10")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit
    }

    private fun setGps(on: Boolean) {
        if (on) {
            if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
                gpsPermission.launch(arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION))
                return
            }
            if (!(getSystemService(LOCATION_SERVICE) as LocationManager).isProviderEnabled(LocationManager.GPS_PROVIDER)) {
                toast(getString(R.string.gps_disabled))
                try {
                    startActivity(Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS))
                } catch (_: Exception) {
                }
            }
        }
        prefs.edit().putBoolean(KEY_GPS, on).apply()
        runGps()
        showMode()
    }

    /** GPS runs only while it is wanted and the app is on the screen. */
    private fun runGps(visible: Boolean = true) {
        val manager = getSystemService(LOCATION_SERVICE) as LocationManager
        manager.removeUpdates(gpsListener)
        gpsNanos = 0L
        if (!visible || !gpsWanted ||
            checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        try {
            manager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 500L, 0f, gpsListener)
        } catch (e: IllegalArgumentException) {
            Log.w(TAG, "no GPS in this device: ${e.message}")
        }
    }

    /** People analysis. Off at every start: it is something one asks for, not a way to drive. */
    private var people = false
    private var peopleSince = 0L
    @Volatile
    private var personNanos = 0L

    private fun setPeople(on: Boolean) {
        people = on
        peopleSince = System.nanoTime()
        personNanos = 0L
        showMode()
        if (on) binding.overlayView.caption(getString(R.string.people_title), getString(R.string.people_info))
        else binding.overlayView.caption(getString(R.string.people_off), "")
    }

    /** People are there but nothing is said about them: the program on the PC is older than this app. */
    private fun adviseOldPc() {
        val now = System.nanoTime()
        if (!people || personNanos != 0L || binding.overlayView.categoryCounts[OverlayView.CAT_PERSON] == 0) return
        if (now - peopleSince < PEOPLE_WAIT_NS) return
        peopleSince = now
        binding.overlayView.caption(getString(R.string.people_title), getString(R.string.people_old_pc))
    }

    private fun setWalking(on: Boolean) {
        prefs.edit().putBoolean(KEY_WALKING, on).apply()
        runGps()
        showMode()
        if (on) binding.overlayView.caption(getString(R.string.walk_title), getString(R.string.walk_info))
        else binding.overlayView.caption(getString(R.string.car_title), getString(R.string.car_info))
    }

    /** Buttons, tip and overlay for the mode; also after the screen was loaded anew. */
    private fun showMode() {
        light(binding.walkButton, walking)
        light(binding.gpsButton, gpsWanted)
        light(binding.peopleButton, people)
        light(binding.nightButton, night)
        client?.analysePeople = people
        encoder?.night = night
        binding.overlayView.people = people
        binding.gpsButton.isVisible = !walking
        binding.modeTip?.isVisible = people || walking || !gpsWanted
        binding.modeTip?.text = if (people) getString(R.string.people_title) + " · " + getString(R.string.people_info)
        else if (walking) getString(R.string.walk_title) + " · " + getString(R.string.walk_info)
        else getString(R.string.gps_title) + " · " + getString(R.string.gps_info)
        binding.overlayView.walking = walking
        binding.overlayView.focal = focal
        showSpeed()
    }

    private val night get() = prefs.getBoolean(KEY_NIGHT, false)

    /** Dark street: the camera may take fewer, longer and brighter pictures. */
    private fun setNight(on: Boolean) {
        prefs.edit().putBoolean(KEY_NIGHT, on).apply()
        showMode()
        cameraProvider?.let { if (cameraBound) attachCamera(it) }
        binding.overlayView.caption(getString(if (on) R.string.night_title else R.string.night_off),
            if (on) getString(R.string.night_info) else "")
    }

    private fun light(button: MaterialButton, on: Boolean) {
        val color = ColorStateList.valueOf(if (on) COLOR_LIVE else 0xFFEEF1F5.toInt())
        button.iconTint = color
        button.setTextColor(color)
        button.isSelected = on
    }

    private fun showSpeed() {
        val known = gpsNanos != 0L && System.nanoTime() - gpsNanos < GPS_FRESH_NS
        binding.overlayView.ownSpeed = if (known) gpsSpeed else Float.NaN
        binding.metricSpeed.text = when {
            !gpsWanted -> ""
            known -> String.format(Locale.US, "%.0f km/h", gpsSpeed * 3.6f)
            else -> "GPS…"
        }
        binding.metricSpeed.isVisible = gpsWanted
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        requestedOrientation = wantedOrientation()
        if (AppCompatDelegate.getApplicationLocales().isEmpty) {
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags("en"))
        }
        if (savedInstanceState == null) prefs.edit().putBoolean(KEY_TEST_VIEW, false).apply()   // fresh launch = own camera
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= 28) window.attributes = window.attributes.apply {
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
        if (Build.VERSION.SDK_INT >= 29) window.isNavigationBarContrastEnforced = false
        inflate()
        setStatus(getString(R.string.hud_disconnected), COLOR_OFF, "")

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    binding.setup.setupPanel.isVisible && connected -> hideSetupPanel()
                    else -> finish()       // the next launch connects again by itself
                }
            }
        })
        (getSystemService(DISPLAY_SERVICE) as DisplayManager).registerDisplayListener(displayListener, null)

        // Not on binding.root: the first start sets the language, which replaces that view.
        window.decorView.postDelayed({
            if (!connected && cameraProvider == null) {
                // Back to the last PC by itself; a code is only asked for the very first time.
                val ip = prefs.getString(KEY_IP, "").orEmpty()
                if (ip.isNotEmpty() || pairKey() != null) connect(Target(ip = ip.ifEmpty { null }))
                else showSetupPanel()
            }
        }, 200)
    }

    private val sideways get() = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE

    /** Loads the screen for the way the phone is held, in the current language. */
    private fun inflate() {
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // Runs while the preview draws, right before the overlay: tells it which frame is shown.
        val follower = binding.overlayView.follower
        binding.previewView.setFrameUpdateListener({ it.run() }) { ts -> follower.previewDraws(ts) }
        val preview = binding.previewView
        binding.overlayView.picture = { if (cameraBound) preview.getChildAt(0) else null }
        if (sideways) binding.overlayView.blockers = listOf(binding.hudCard, binding.topButtons)
        // Tap the picture to hide every control; tap again to bring them back.
        binding.root.setOnClickListener { setHudVisible(!binding.topButtons.isVisible) }
        binding.panelButton?.setOnClickListener {
            prefs.edit().putBoolean(KEY_PANEL_HIDDEN, !prefs.getBoolean(KEY_PANEL_HIDDEN, false)).apply()
            showPanel()
        }
        showPanel()
        binding.cameraHost.addOnLayoutChangeListener { host, l, t, r, b, ol, ot, or, ob ->
            if (ob > ot && (r - l != or - ol || b - t != ob - ot)) host.post { if (host === binding.cameraHost) pictureResized() }
        }
        binding.hudCard.setOnClickListener {       // the numbers behind the numbers
            val more = !binding.detailText.isVisible
            binding.detailText.isVisible = more
            if (sideways) binding.counts.root.isVisible = more
        }
        binding.disconnectButton.setOnClickListener { disconnect() }
        binding.settingsButton.setOnClickListener { showSetupPanel() }
        binding.rotateButton.setOnClickListener { turn() }
        binding.recordButton.setOnClickListener { toggleRecording() }
        binding.nextMediaButton.setOnClickListener { mediaSource?.next() }
        binding.gpsButton.setOnClickListener { setGps(!gpsWanted) }
        binding.walkButton.setOnClickListener { setWalking(!walking) }
        binding.peopleButton.setOnClickListener { setPeople(!people) }
        binding.nightButton.setOnClickListener { setNight(!night) }
        showMode()
        showRecording()
        bindSetupPanel()
        applyInsets()
    }

    private fun showPanel() {
        val hidden = prefs.getBoolean(KEY_PANEL_HIDDEN, false)
        binding.panelBody?.isVisible = !hidden
        binding.panelButton?.rotation = if (hidden) 180f else 0f
        binding.cameraHost.fill = hidden || !binding.topButtons.isVisible
    }

    /** Panel shown or hidden: boxes of the old picture no longer fit, test media is cut anew. */
    private fun pictureResized() {
        val udp = client ?: return
        firstFrame = udp.lastSentId + 1
        binding.overlayView.reset()
        val enc = encoder ?: return
        mediaSource?.let { startMedia(it.restartIn(binding.cameraHost, enc)) }
    }

    /** Phone turned or language changed: new screen, same connection. */
    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val old = binding
        recorder.stop()            // it records the old screen's boxes
        inflate()
        binding.statusTitle.text = old.statusTitle.text
        binding.statusDot.backgroundTintList = old.statusDot.backgroundTintList
        binding.statusText.text = old.statusText.text
        binding.statusText.isVisible = old.statusText.isVisible
        if (!connected) setStatus(getString(R.string.hud_disconnected), COLOR_OFF, "")
        if (old.setup.setupPanel.isVisible) {
            showSetupPanel()
            showAdvanced(old.setup.advancedBox.isVisible)
            binding.setup.codeInput.setText(old.setup.codeInput.text)
            binding.setup.ipInput.setText(old.setup.ipInput.text)
            binding.setup.testViewCheck.isChecked = old.setup.testViewCheck.isChecked
        }

        val udp = client ?: return
        val previous = encoder ?: return
        firstFrame = udp.lastSentId + 1
        previous.stop()
        val enc = FrameEncoder(udp, binding.overlayView.follower).also { it.night = night }
        encoder = enc
        encBase = 0
        enc.start()
        val media = mediaSource
        if (media != null) startMedia(media.restartIn(binding.cameraHost, enc)) else ensureCameraBound()
    }

    // ------------------------------------------------------------------
    // Upright / sideways
    // ------------------------------------------------------------------

    private fun wantedOrientation() = when (if (turnedByHand != 0) turnedByHand else prefs.getInt(KEY_ORIENTATION, 0)) {
        1 -> ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        2 -> ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
        else -> ActivityInfo.SCREEN_ORIENTATION_SENSOR
    }

    /** The rotate button: turn now, and follow the phone again once it was really turned. */
    private fun turn() {
        turnedByHand = if (sideways) 1 else 2
        prefs.edit().putInt(KEY_ORIENTATION, 0).apply()
        requestedOrientation = wantedOrientation()
        if (heldAs.canDetectOrientation()) heldAs.enable()
    }

    private val heldAs by lazy {
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(degrees: Int) {
                if (degrees == ORIENTATION_UNKNOWN) return
                val held = when (degrees % 180) {
                    in 0..25, in 155..179 -> 1
                    in 65..115 -> 2
                    else -> return
                }
                if (held != turnedByHand) return
                turnedByHand = 0
                disable()
                requestedOrientation = wantedOrientation()
            }
        }
    }

    /** Turning the phone from one side to the other (180 degrees) is no configuration change. */
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(id: Int) = Unit
        override fun onDisplayRemoved(id: Int) = Unit
        override fun onDisplayChanged(id: Int) {
            val rotation = binding.root.display?.rotation ?: return
            if (analysis?.targetRotation == rotation) return
            analysis?.targetRotation = rotation
            preview?.targetRotation = rotation
        }
    }

    override fun onStart() {
        super.onStart()
        runGps()
        showSpeed()
    }

    override fun onStop() {
        super.onStop()
        recorder.stop()
        runGps(visible = false)
    }

    override fun onResume() {
        super.onResume()
        // Returning from the permission prompt: the pipeline may already be up.
        if (connected && encoder != null && mediaSource == null) ensureCameraBound()
    }

    override fun onPause() {
        super.onPause()
        // The camera is released whenever the app leaves the foreground; socket and
        // encoder threads stay alive so a permission dialog does not kill the stream.
        if (cameraBound && (client?.isRunning != true || isFinishing)) {
            unbindCamera()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        (getSystemService(DISPLAY_SERVICE) as DisplayManager).unregisterDisplayListener(displayListener)
        heldAs.disable()
        stopPipeline()
        analysisExecutor.shutdownNow()
    }

    /**
     * The picture goes to every edge; controls keep clear of system bars, camera hole and
     * keyboard. Sideways the bars (with the three navigation buttons) are hidden while the
     * picture is on: they took a tenth of the screen. A swipe from the edge shows them.
     */
    private fun applyInsets() {
        val bars = WindowInsetsCompat.Type.systemBars()
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val safe = insets.getInsets(bars or WindowInsetsCompat.Type.displayCutout())
            val typing = insets.getInsets(WindowInsetsCompat.Type.ime()).bottom
            binding.insetLayer.setPadding(safe.left, safe.top, safe.right, safe.bottom)
            binding.setup.setupPanel.setPadding(safe.left, safe.top, safe.right, maxOf(safe.bottom, typing))
            insets
        }
        ViewCompat.requestApplyInsets(binding.root)     // a screen loaded later is not told by itself
        showSystemBars()
    }

    private fun showSystemBars() {
        val control = WindowInsetsControllerCompat(window, binding.root)
        control.isAppearanceLightStatusBars = false
        control.isAppearanceLightNavigationBars = false
        control.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        if (sideways && !binding.setup.setupPanel.isVisible) control.hide(WindowInsetsCompat.Type.systemBars())
        else control.show(WindowInsetsCompat.Type.systemBars())
    }

    // ------------------------------------------------------------------
    // Setup panel (startup screen and settings)
    // ------------------------------------------------------------------

    private fun bindSetupPanel() {
        val setup = binding.setup
        if (sideways) {                            // connection | options
            setup.columns.orientation = LinearLayout.HORIZONTAL
            for (column in listOf(setup.connectColumn, setup.optionsColumn)) {
                column.layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            setup.optionsColumn.updatePadding(left = dp(32))
        } else {
            setup.optionsColumn.updatePadding(top = dp(20))
        }
        setup.connectButton.setOnClickListener { onConnectClicked() }
        setup.closeButton.setOnClickListener { hideSetupPanel() }
        setup.advancedButton.setOnClickListener { showAdvanced(!setup.advancedBox.isVisible) }
        setup.codeInput.onComplete = { onConnectClicked() }
        for (field in listOf(setup.codeInput, setup.ipInput)) field.setOnEditorActionListener { _, action, _ ->
            (action == EditorInfo.IME_ACTION_DONE).also { if (it) onConnectClicked() }
        }

        setup.powerOffButton.setOnClickListener { askPowerOff() }

        val choices = listOf(setup.orientAuto, setup.orientPortrait, setup.orientLandscape)
        setup.orientationGroup.check(choices[prefs.getInt(KEY_ORIENTATION, 0)].id)
        setup.orientationGroup.addOnButtonCheckedListener { _, id, checked ->
            if (checked) {
                turnedByHand = 0
                prefs.edit().putInt(KEY_ORIENTATION, choices.indexOfFirst { it.id == id }).apply()
                showRecording()
            }
        }

        val tag = AppCompatDelegate.getApplicationLocales().toLanguageTags()
            .ifEmpty { resources.configuration.locales[0].language }.substringBefore('-')
        val current = LANG_TAGS.indexOf(if (tag == "in") "id" else tag).coerceAtLeast(0)
        setup.languageButton.text = LANG_NAMES[current]
        setup.languageButton.setOnClickListener {
            MaterialAlertDialogBuilder(this).setTitle(R.string.language)
                .setSingleChoiceItems(LANG_NAMES.toTypedArray(), current) { dialog, i ->
                    dialog.dismiss()
                    AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(LANG_TAGS[i]))
                }.show()
        }
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    /** Test media = videos/photos in the app folder; the hint says where. */
    private fun refreshTestMediaOption() {
        val files = MediaTestSource.files(this)
        val path = MediaTestSource.folder(this)?.absolutePath ?: "?"
        binding.setup.testViewCheck.isEnabled = files.isNotEmpty()
        binding.setup.testViewCheck.isChecked = files.isNotEmpty() && prefs.getBoolean(KEY_TEST_VIEW, false)
        binding.setup.setupHint.text = if (files.isEmpty()) getString(R.string.test_media_empty, path)
        else getString(R.string.test_media_hint, path, files.size)
    }

    private fun showSetupPanel() {
        refreshTestMediaOption()
        val setup = binding.setup
        val ip = prefs.getString(KEY_IP, "").orEmpty()
        val paired = pairKey() != null
        setup.setupTitle.setText(if (paired) R.string.button_settings else R.string.dialog_title)
        setup.setupSubtitle.text = if (paired) "✓ " + prefs.getString(KEY_PC_NAME, "PC")
        else getString(R.string.dialog_subtitle)
        setup.setupSubtitle.setTextColor(if (paired) COLOR_LIVE else 0xFF98A2B0.toInt())
        setup.codeInput.setText("")
        setup.ipInput.setText(ip)
        setup.powerOffButton.isVisible = paired
        showAdvanced(ip.isNotEmpty())
        showCodeError(false)
        setup.ipLayout.error = null
        setup.setupPhoto.setImageResource(R.drawable.setup_photo)
        setup.setupPanel.isVisible = true
        showSystemBars()
    }

    /** A paired phone needs no code; the field for another PC's code is kept in here. */
    private fun showAdvanced(open: Boolean) {
        val setup = binding.setup
        val askCode = open || pairKey() == null
        setup.advancedBox.isVisible = open
        setup.codeHeading.isVisible = askCode
        setup.codeInput.isVisible = askCode
        if (!askCode) {
            setup.codeInput.setText("")
            showCodeError(false)
        }
    }

    private fun showCodeError(wrong: Boolean) {
        binding.setup.codeInput.invalid = wrong
        binding.setup.codeError.isVisible = wrong
    }

    private fun hideSetupPanel() {
        binding.setup.setupPanel.isVisible = false
        binding.setup.setupPhoto.setImageDrawable(null)        // 4 MB, and as much on the graphics chip
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        imm.hideSoftInputFromWindow(binding.root.windowToken, 0)
        showSystemBars()
    }

    private fun onConnectClicked() {
        val setup = binding.setup
        val ip = setup.ipInput.text?.toString()?.trim().orEmpty()
        val code = setup.codeInput.text?.toString().orEmpty()

        setup.ipLayout.error = null
        showCodeError(false)
        when {
            code.isNotEmpty() && code.length != PcLink.CODE_LENGTH -> showCodeError(true)
            code.isEmpty() && ip.isNotEmpty() && !isValidIpv4(ip) -> {
                showAdvanced(true)
                setup.ipLayout.error = getString(R.string.error_ip_format)
            }
            code.isEmpty() && ip.isEmpty() && pairKey() == null -> showCodeError(true)
            else -> {
                if (code.isEmpty()) prefs.edit().putString(KEY_IP, ip).apply()
                prefs.edit().putBoolean(KEY_TEST_VIEW, setup.testViewCheck.isChecked).apply()
                hideSetupPanel()
                connect(if (code.isNotEmpty()) Target(code = code) else Target(ip = ip.ifEmpty { null }))
            }
        }
    }

    /** Password set on the PC -> the PC checks it and shuts down. Nothing is kept on the phone. */
    private fun askPowerOff() {
        val key = pairKey() ?: return
        val view = PowerOffBinding.inflate(layoutInflater)
        val dialog = MaterialAlertDialogBuilder(this).setTitle(R.string.power_off).setMessage(R.string.off_ask)
            .setView(view.root)
            .setBackgroundInsetTop(dp(12)).setBackgroundInsetBottom(dp(12))      // 80 dp left no room for the buttons
            .setPositiveButton(R.string.power_off, null)      // set below: it must not close the dialog
            .setNegativeButton(R.string.button_cancel, null)
            .create()
        dialog.setCanceledOnTouchOutside(false)
        dialog.window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        dialog.show()
        val send = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
        send.isEnabled = false
        var asking = false
        view.password.doAfterTextChanged { send.isEnabled = !asking && !it.isNullOrEmpty() }
        send.setOnClickListener {
            asking = true
            send.isEnabled = false
            view.passwordLayout.error = null
            view.passwordLayout.helperText = getString(R.string.off_sending)
            val password = view.password.text.toString()
            lifecycleScope.launch {
                val answer = withContext(Dispatchers.IO) { PcLink(key, false, "") {}.powerOff(password) }
                if (answer == "ok") {
                    toast(getString(R.string.off_ok))
                    dialog.dismiss()
                    disconnect()                              // do not search for a PC that is off
                    return@launch
                }
                view.passwordLayout.helperText = null
                view.passwordLayout.error = getString(when (answer) {
                    "wrong" -> R.string.off_wrong
                    "none" -> R.string.off_none
                    "wait" -> R.string.off_wait
                    "fail" -> R.string.off_fail
                    else -> R.string.off_silent
                })
                asking = false
                send.isEnabled = !view.password.text.isNullOrEmpty()
            }
        }
        view.password.setOnEditorActionListener { _, _, _ ->
            if (send.isEnabled) send.performClick()
            true
        }
        view.password.requestFocus()
    }

    private fun pairKey(): ByteArray? =
        prefs.getString(KEY_PAIR, null)?.takeIf { it.length == 64 }?.let(PcLink::unhex)

    /** Strict dotted-quad check (hostnames would add DNS latency to startup). */
    private fun isValidIpv4(value: String): Boolean {
        val parts = value.split('.')
        if (parts.size != 4) return false
        return parts.all { part ->
            part.isNotEmpty() && part.length <= 3 && part.all(Char::isDigit) &&
                part.toInt() in 0..255
        }
    }

    private fun connect(target: Target) {
        val useMedia = prefs.getBoolean(KEY_TEST_VIEW, false) && MediaTestSource.files(this).isNotEmpty()
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted || useMedia) {
            startStreaming(target)
        } else {
            pendingTarget = target
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    // ------------------------------------------------------------------
    // Streaming pipeline
    // ------------------------------------------------------------------

    private fun startStreaming(target: Target) {
        if (target.ip != null) {
            stopPipeline()
            endpointLabel = getString(R.string.hud_endpoint_format, target.ip, DEFAULT_PORT)
            setStatus(getString(R.string.hud_connecting), COLOR_WAIT,
                getString(R.string.connecting_to, target.ip, DEFAULT_PORT))
            startPipeline { listener -> UdpClient(target.ip, DEFAULT_PORT, listener) }
        } else {
            searchPc(target.code)
        }
    }

    /** Finds the PC over the internet (pairing first if a code was typed), then streams to it. */
    private fun searchPc(code: String?) {
        stopPipeline()
        connected = true                       // back / Disconnect stop the search
        setStatus(getString(R.string.hud_connecting), COLOR_WAIT, getString(R.string.searching_pc))
        val saved = pairKey()
        lifecycleScope.launch {
            val key = if (code != null) withContext(Dispatchers.Default) { PcLink.codeKey(code) } else saved
            if (key == null || !connected || link != null || client != null) return@launch
            lateinit var search: PcLink
            search = PcLink(key, code != null, android.os.Build.MODEL) { state ->
                runOnUiThread {
                    if (link === search) when (state) {
                        PcLink.State.SEARCHING -> setStatus(getString(R.string.hud_connecting), COLOR_WAIT,
                            getString(R.string.searching_pc))
                        PcLink.State.NOT_FOUND -> setStatus(getString(R.string.hud_waiting), COLOR_WAIT,
                            getString(R.string.pc_not_found))
                        PcLink.State.NO_PATH -> setStatus(getString(R.string.hud_error), COLOR_ERROR,
                            getString(R.string.no_path))
                    }
                }
            }
            link = search
            val found = withContext(Dispatchers.IO) { search.connect() } ?: return@launch
            if (link !== search || isFinishing || isDestroyed) {
                withContext(Dispatchers.IO) { found.socket.close() }
                return@launch
            }
            link = null
            // From now on the paired PC is the target, also for the next launch.
            prefs.edit().putString(KEY_PAIR, PcLink.hex(found.key)).putString(KEY_PC_NAME, found.pcName)
                .remove(KEY_IP).apply()
            endpointLabel = found.pcName
            direct = true
            startPipeline { listener -> UdpClient(found.pcName, DEFAULT_PORT, listener, found.session, found.socket) }
        }
    }

    private fun startPipeline(makeClient: (UdpClient.Listener) -> UdpClient) {
        sessionStartNanos = System.nanoTime()
        windowStartNanos = System.nanoTime()
        replyBase = 0; detBase = 0; encBase = 0
        replyFps = 0f; detFps = 0f; encFps = 0f
        firstFrame = 0

        val udp = makeClient(object : UdpClient.Listener {
            override fun onDetectionFrame(frame: DetectionFrame) {
                // UDP thread: swap the immutable snapshot; the Choreographer
                // schedules the next draw. No view mutation happens here.
                if (frame.frameId >= firstFrame) binding.overlayView.setFrame(frame)
            }

            override fun onPerson(person: PersonInfo) {
                personNanos = System.nanoTime()
                binding.overlayView.peopleLayer.put(person)
            }

            override fun onClientError(message: String) {
                Log.w(TAG, "udp error: $message")
            }
        })
        val enc = FrameEncoder(udp, binding.overlayView.follower).also { it.night = night }
        udp.analysePeople = people
        client = udp
        encoder = enc

        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) { udp.start() }
            } catch (e: Exception) {
                Log.e(TAG, "cannot start UDP client", e)
                toast("${getString(R.string.hud_error)}: ${e.message}")
                stopPipeline()
                setStatus(getString(R.string.hud_error), COLOR_ERROR, e.message ?: "")
                return@launch
            }
            if (isFinishing || isDestroyed) return@launch

            enc.start()
            connected = true
            val useMedia = prefs.getBoolean(KEY_TEST_VIEW, false)
            if (!(useMedia && startMediaSource(enc))) ensureCameraBound()
            startHudUpdates()
        }
    }

    /** Binds the camera only if it is not already bound (permission round-trip). */
    private fun ensureCameraBound() {
        if (encoder == null) return
        val provider = cameraProvider
        if (recorder.active && cameraBound) return       // connected again: the video goes on
        if (provider != null) {
            attachCamera(provider)
            return
        }
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val ready = future.get()
                cameraProvider = ready
                if (encoder != null) attachCamera(ready)
            } catch (e: Exception) {
                Log.e(TAG, "camera provider failed", e)
                toast("${getString(R.string.cap_camera)}: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * The fastest FIXED frame rate the back camera supports (e.g. [30,30]).
     *
     * Asking for an unsupported range ([60,60] on a 30 FPS sensor) is either
     * rejected or silently replaced by a variable range that drops to 15 FPS in
     * dim light. A fixed range from the camera's own list keeps the frame pacing
     * steady, which is what the PC's tracker relies on. Only in night mode the rate may fall
     * (to 15: below, moving things are mere smears).
     */
    @OptIn(ExperimentalCamera2Interop::class)
    private fun bestFpsRange(provider: ProcessCameraProvider): Range<Int>? = try {
        val info = CameraSelector.DEFAULT_BACK_CAMERA.filter(provider.availableCameraInfos).firstOrNull()
        val ranges = info?.let {
            Camera2CameraInfo.from(it)
                .getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
        }
        ranges?.filter { it.upper <= MAX_FPS }
            ?.sortedWith(compareByDescending<Range<Int>> { it.upper }.thenByDescending { it.lower })
            ?.let { all -> all.filter { night && it.upper <= 30 && it.lower >= 14 }.minByOrNull { it.lower } ?: all.firstOrNull() }
    } catch (e: Exception) {
        Log.w(TAG, "fps ranges unavailable: ${e.message}")
        null
    }

    /** Focal length / longer side of the back camera's sensor: turns box sizes into metres. */
    @OptIn(ExperimentalCamera2Interop::class)
    private fun lens(provider: ProcessCameraProvider): Float? = try {
        CameraSelector.DEFAULT_BACK_CAMERA.filter(provider.availableCameraInfos).firstOrNull()?.let {
            val camera = Camera2CameraInfo.from(it)
            val size = camera.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val length = camera.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            if (size == null || length == null) null else length / maxOf(size.width, size.height)
        }?.also { Log.i(TAG, "lens: focal / long side = $it") }?.takeIf { it in 0.5f..1.2f }
    } catch (e: Exception) {
        Log.w(TAG, "lens unknown: ${e.message}")
        null
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun attachCamera(provider: ProcessCameraProvider, forVideo: Boolean = false) {
        previewForVideo = forVideo
        val fps = bestFpsRange(provider)
        focal = lens(provider) ?: focal
        binding.overlayView.focal = focal
        Log.i(TAG, "capture fps range: $fps")

        val previewBuilder = Preview.Builder()
            .setResolutionSelector(resolutionSelector(if (forVideo) PREVIEW_LONG_VIDEO else PREVIEW_LONG))
        val analysisBuilder = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector(ANALYSIS_LONG))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)

        // Same fixed rate on both streams; stabilisation off (it lowers the rate
        // and adds a frame of latency on most devices).
        for (builder in listOf(Camera2Interop.Extender(previewBuilder), Camera2Interop.Extender(analysisBuilder))) {
            if (fps != null) {
                builder.setCaptureRequestOption(
                    android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps)
            }
            builder.setCaptureRequestOption(
                android.hardware.camera2.CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                android.hardware.camera2.CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF,
            )
        }

        val preview = previewBuilder.build().apply { setSurfaceProvider(binding.previewView.surfaceProvider) }
        val analysis = analysisBuilder.build().apply {
            setAnalyzer(analysisExecutor) { image: ImageProxy -> encoder?.submit(image) ?: image.close() }
        }

        this.preview = preview
        this.analysis = analysis
        try {
            provider.unbindAll()
            val camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            camera.cameraInfo.exposureState.let { ev ->
                val steps = if (night) (NIGHT_EV / ev.exposureCompensationStep.toFloat()).toInt() else 0
                if (ev.isExposureCompensationSupported)
                    camera.cameraControl.setExposureCompensationIndex(ev.exposureCompensationRange.clamp(steps))
            }
            cameraBound = true
            binding.previewView.visibility = View.VISIBLE
            Log.i(TAG, "camera bound: preview + analysis @ $fps fps")
        } catch (e: Exception) {
            cameraBound = false
            Log.e(TAG, "camera bind failed", e)
            toast("${getString(R.string.cap_camera)}: ${e.message}")
        }
        showRecording()
    }

    private fun unbindCamera() {
        recorder.stop()
        try {
            cameraProvider?.unbindAll()
        } catch (_: Exception) {
        }
        cameraBound = false
        showRecording()
    }

    /**
     * Sideways 16:9, closest to the wide screen (the encoder crops the rest). Upright 4:3,
     * the whole sensor: 16:9 would leave a third less of the street to the left and right.
     * Both streams use the same shape, so both show the same part of the scene.
     */
    private fun resolutionSelector(long: Int): ResolutionSelector {
        val wide = sideways
        return ResolutionSelector.Builder()
            .setAspectRatioStrategy(if (wide) AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
                else AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    android.util.Size(long, if (wide) long * 9 / 16 else long * 3 / 4),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                )
            )
            // While recording, most phones give preview and video one shared stream. A single 4:3
            // size in the list makes CameraX cut the video out of 1440x1080: 720p.
            .setResolutionFilter { sizes, _ ->
                if (!wide) sizes
                else sizes.filter { abs(it.width * 9f / (it.height * 16f) - 1f) < 0.02f }.ifEmpty { sizes }
            }
            .build()
    }

    /** Plays the test videos/photos instead of the camera. False if none exist. */
    private fun startMediaSource(frameEncoder: FrameEncoder): Boolean {
        val source = MediaTestSource(this, binding.cameraHost, frameEncoder)
        if (!source.isAvailable()) return false
        unbindCamera()
        startMedia(source)
        return true
    }

    private fun startMedia(source: MediaTestSource) {
        mediaSource = source
        binding.previewView.visibility = View.INVISIBLE
        binding.nextMediaButton.isVisible = true
        // once the host is laid out
        binding.cameraHost.post { if (mediaSource === source) source.start() }
    }

    // ------------------------------------------------------------------
    // HUD
    // ------------------------------------------------------------------

    private fun startHudUpdates() {
        lifecycleScope.launch {
            val udp = client ?: return@launch
            while (connected && client === udp) {
                val enc = encoder ?: break
                val now = System.nanoTime()
                val elapsed = (now - windowStartNanos) / 1e9f
                if (elapsed >= 0.5f) {
                    replyFps = (udp.repliesReceived - replyBase) / elapsed
                    detFps = (udp.detectionFrames - detBase) / elapsed
                    encFps = (enc.encodedFrames - encBase).coerceAtLeast(0) / elapsed
                    replyBase = udp.repliesReceived
                    detBase = udp.detectionFrames
                    encBase = enc.encodedFrames
                    windowStartNanos = now
                }
                updateHud(udp, enc)
                val quietMs = minOf(udp.millisSinceLastReply(), (now - sessionStartNanos) / 1_000_000)
                if (direct && quietMs > RELINK_MS && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                    Log.i(TAG, "direct connection silent, looking for the PC again")
                    searchPc(null)         // network changed, PC restarted, ...
                    break
                }
                delay(250)
            }
        }
    }

    private fun updateHud(udp: UdpClient, enc: FrameEncoder) {
        val silenceMs = udp.millisSinceLastReply()
        val media = mediaSource
        val where = if (media != null && media.currentName.isNotEmpty())
            getString(R.string.hud_media_format, media.currentName) else endpointLabel
        when {
            udp.lastError != null ->
                setStatus(getString(R.string.hud_error), COLOR_ERROR, udp.lastError ?: "")
            silenceMs == Long.MAX_VALUE ->
                setStatus(getString(R.string.hud_waiting), COLOR_WAIT, getString(R.string.waiting_server))
            silenceMs > 2000 ->
                setStatus(getString(R.string.hud_no_reply), COLOR_ERROR, getString(R.string.hud_no_reply_detail))
            else -> setStatus(getString(R.string.hud_connected), COLOR_LIVE,
                if (sideways && !binding.detailText.isVisible) "" else where)
        }
        val live = silenceMs <= 2000
        showSpeed()
        if (live) adviseOldPc()
        if (live && !gpsAdvised) {
            gpsAdvised = true
            if (!walking && !gpsWanted) binding.overlayView.caption(getString(R.string.gps_title), getString(R.string.gps_info))
        }
        binding.metricDetect.text = if (live) String.format(Locale.US, "%.0f/s", detFps) else ""
        binding.metricLatency.text = if (live && udp.averageLatencyMs > 0f)
            String.format(Locale.US, "%.0f ms", udp.averageLatencyMs) else ""

        val counts = binding.overlayView.categoryCounts
        binding.counts.countVehicle.text = counts[OverlayView.CAT_VEHICLE].toString()
        binding.counts.countPerson.text = counts[OverlayView.CAT_PERSON].toString()
        binding.counts.countAnimal.text = counts[OverlayView.CAT_ANIMAL].toString()
        binding.counts.countPlate.text = binding.overlayView.plateCount.toString()

        // Frames that produced no detection reply: an honest loss indicator.
        val sent = udp.framesSent.coerceAtLeast(1)
        val lost = (sent - udp.detectionFrames).coerceAtLeast(0)
        binding.detailText.text = String.format(
            Locale.US, getString(R.string.hud_detail_format),
            enc.lastFrameBytes / 1024f, enc.lastEncodeMs,
            lost * 100f / sent, binding.overlayView.drawFps,
        )
    }

    private fun setStatus(title: String, color: Int, detail: String) {
        binding.statusTitle.text = title
        binding.statusDot.backgroundTintList = ColorStateList.valueOf(color)
        binding.statusText.text = detail
        binding.statusText.isVisible = detail.isNotEmpty()
    }

    private fun stopPipeline() {
        connected = false
        direct = false
        link?.cancel()
        link = null
        mediaSource?.stop()
        mediaSource = null
        binding.nextMediaButton.visibility = View.GONE
        binding.previewView.visibility = View.VISIBLE
        encoder?.stop()
        encoder = null
        client?.stop()
        client = null
        if (!recorder.active) unbindCamera()       // a lost connection does not end the video
        binding.overlayView.reset()
        val numbers = binding.counts
        for (v in listOf(numbers.countVehicle, numbers.countPerson, numbers.countAnimal, numbers.countPlate)) v.text = "0"
        for (v in listOf(binding.metricDetect, binding.metricLatency, binding.detailText)) v.text = ""
    }

    private fun disconnect() {
        recorder.stop()
        stopPipeline()
        setStatus(getString(R.string.hud_disconnected), COLOR_OFF, "")
        showSetupPanel()
    }

    /** Shows or hides every on-screen control so the picture can be seen alone. */
    private fun setHudVisible(visible: Boolean) {
        val state = if (visible) View.VISIBLE else View.GONE
        binding.hudCard.visibility = state
        binding.topButtons.visibility = state
        binding.hiddenHint.visibility = if (visible) View.GONE else View.VISIBLE
        showPanel()
        showRecording()
    }

    private fun toast(message: String) {
        runOnUiThread { Toast.makeText(this, message, Toast.LENGTH_LONG).show() }
    }
}
