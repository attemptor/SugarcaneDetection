// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2021 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

package com.tencent.modelncnn;
import android.app.Activity;
import android.content.ContentResolver;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * SLDD 图像检测页。
 * 检测流程：选择图片 → 解码为可写 ARGB_8888 Bitmap → native 推理并原地绘制 →
 * 回填 ImageView。
 */
public class ImageDetectActivity extends Activity
{
    private static final String TAG = "ImageDetectActivity";

    private static final int REQUEST_PICK_IMAGE = 1001;

    private static final int MAX_DECODE_SIZE = 1280;

    private static final int IMAGE_MODEL_ID = 0;
    private static final int IMAGE_CPU_GPU = 0;

    private static final String[] CLASS_NAMES = {
        "RedRot", "RingSpot", "BacterialBlight", "Rust", "Health", "Mosaic", "Yellow"
    };

    private final ModelNcnn modelncnn = new ModelNcnn();
    private final Map<String, String> diseaseMap = new HashMap<String, String>();
    private ImageView imageView;
    private TextView textHint;
    private TextView textStatus;
    private TextView textDiseaseInfo;
    private Button buttonSelect;
    private Button buttonDetect;
    private Bitmap currentBitmap = null;
    private boolean modelReady = false;
    private boolean detecting = false;

    @Override
    public void onCreate(Bundle savedInstanceState)
    {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_image_detect);

        imageView = (ImageView) findViewById(R.id.imageView);
        textHint = (TextView) findViewById(R.id.textHint);
        textStatus = (TextView) findViewById(R.id.textStatus);
        textDiseaseInfo = (TextView) findViewById(R.id.textDiseaseInfo);
        buttonSelect = (Button) findViewById(R.id.buttonSelect);
        buttonDetect = (Button) findViewById(R.id.buttonDetect);

        initDiseaseMap();

        buttonDetect.setEnabled(false);

        modelReady = modelncnn.loadImageModel(getAssets(), IMAGE_MODEL_ID, IMAGE_CPU_GPU);
        if (!modelReady)
        {
            Log.e(TAG, "loadImageModel failed");
            Toast.makeText(this, R.string.msg_model_load_failed, Toast.LENGTH_LONG).show();
        }

        buttonSelect.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                pickImage();
            }
        });

        buttonDetect.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                detect();
            }
        });

        findViewById(R.id.buttonBack).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                finish();
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data)
    {
        super.onActivityResult(requestCode, resultCode, data);

        if (requestCode != REQUEST_PICK_IMAGE || resultCode != RESULT_OK)
            return;

        if (data == null || data.getData() == null)
            return;

        Bitmap bitmap = decodeBitmap(data.getData());
        if (bitmap == null)
        {
            Toast.makeText(this, R.string.msg_image_decode_failed, Toast.LENGTH_SHORT).show();
            return;
        }

        // 换图时释放上一张，避免反复选图造成内存持续增长
        if (currentBitmap != null && currentBitmap != bitmap)
        {
            currentBitmap.recycle();
        }

        currentBitmap = bitmap;
        imageView.setImageBitmap(currentBitmap);
        textHint.setVisibility(View.GONE);
        textStatus.setText(R.string.hint_caption_image);
        // 换图后清空上一次的病害信息，避免旧结果残留
        resetDiseaseInfo();
        buttonDetect.setEnabled(true);
    }

    private void pickImage()
    {
        if (detecting)
            return;

        Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
        intent.setType("image/*");
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        try
        {
            startActivityForResult(Intent.createChooser(intent, getString(R.string.btn_select_image)), REQUEST_PICK_IMAGE);
        }
        catch (Exception e)
        {
            Log.e(TAG, "no image picker", e);
            Toast.makeText(this, R.string.msg_no_picker, Toast.LENGTH_SHORT).show();
        }
    }

    private Bitmap decodeBitmap(Uri uri)
    {
        ContentResolver cr = getContentResolver();
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        InputStream is = null;
        try
        {
            is = cr.openInputStream(uri);
            BitmapFactory.decodeStream(is, null, bounds);
        }
        catch (Exception e)
        {
            Log.e(TAG, "decode bounds failed", e);
            return null;
        }
        finally
        {
            closeQuietly(is);
        }

        if (bounds.outWidth <= 0 || bounds.outHeight <= 0)
            return null;

        int longSide = Math.max(bounds.outWidth, bounds.outHeight);
        int sampleSize = 1;
        while (longSide / sampleSize > MAX_DECODE_SIZE)
        {
            sampleSize *= 2;
        }

        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sampleSize;
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap decoded = null;
        try
        {
            is = cr.openInputStream(uri);
            decoded = BitmapFactory.decodeStream(is, null, opts);
        }
        catch (Exception e)
        {
            Log.e(TAG, "decode stream failed", e);
            return null;
        }
        catch (OutOfMemoryError e)
        {
            Log.e(TAG, "decode out of memory", e);
            return null;
        }
        finally
        {
            closeQuietly(is);
        }

        if (decoded == null)
            return null;

        if (Math.max(decoded.getWidth(), decoded.getHeight()) > MAX_DECODE_SIZE)
        {
            int dstW;
            int dstH;
            if (decoded.getWidth() >= decoded.getHeight())
            {
                dstW = MAX_DECODE_SIZE;
                dstH = (int) ((float) decoded.getHeight() * MAX_DECODE_SIZE / decoded.getWidth());
            }
            else
            {
                dstH = MAX_DECODE_SIZE;
                dstW = (int) ((float) decoded.getWidth() * MAX_DECODE_SIZE / decoded.getHeight());
            }
            dstW = Math.max(dstW, 1);
            dstH = Math.max(dstH, 1);

            Bitmap scaled = Bitmap.createScaledBitmap(decoded, dstW, dstH, true);
            if (scaled != decoded)
            {
                decoded.recycle();
                decoded = scaled;
            }
        }

        if (decoded.getConfig() != Bitmap.Config.ARGB_8888 || !decoded.isMutable())
        {
            Bitmap copy = decoded.copy(Bitmap.Config.ARGB_8888, true);
            decoded.recycle();
            if (copy == null)
                return null;
            return copy;
        }

        return decoded;
    }

    private static void closeQuietly(InputStream is)
    {
        if (is == null)
            return;
        try
        {
            is.close();
        }
        catch (Exception ignore)
        {
        }
    }

    private void detect()
    {
        if (currentBitmap == null)
        {
            Toast.makeText(this, R.string.msg_no_image, Toast.LENGTH_SHORT).show();
            return;
        }
        if (!modelReady)
        {
            Toast.makeText(this, R.string.msg_model_load_failed, Toast.LENGTH_LONG).show();
            return;
        }
        if (detecting)
            return;

        detecting = true;
        buttonDetect.setEnabled(false);
        buttonSelect.setEnabled(false);
        textStatus.setText(R.string.hint_caption_image);

        final Bitmap source = currentBitmap;

        new Thread(new Runnable() {
            @Override
            public void run() {
                Bitmap work = null;
                final int[] labels;
                try
                {
                    work = source.copy(Bitmap.Config.ARGB_8888, true);
                }
                catch (OutOfMemoryError e)
                {
                    Log.e(TAG, "copy bitmap out of memory", e);
                    work = null;
                }

                labels = (work == null) ? null : modelncnn.detectImage(work);

                final Bitmap workBitmap = work;
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        onDetectFinished(labels, workBitmap);
                    }
                });
            }
        }).start();
    }

    private void onDetectFinished(int[] labels, Bitmap workBitmap)
    {
        detecting = false;
        buttonDetect.setEnabled(true);
        buttonSelect.setEnabled(true);

        if (labels == null || workBitmap == null)
        {
            if (workBitmap != null)
                workBitmap.recycle();
            Toast.makeText(this, R.string.msg_detect_failed, Toast.LENGTH_SHORT).show();
            return;
        }

        Bitmap old = currentBitmap;
        currentBitmap = workBitmap;
        imageView.setImageBitmap(currentBitmap);
        if (old != null && old != currentBitmap)
            old.recycle();

        textHint.setVisibility(View.GONE);
        textStatus.setText(getString(R.string.msg_detect_done, labels.length));
        showDiseaseInfo(labels);
        Toast.makeText(this, getString(R.string.msg_detect_done, labels.length), Toast.LENGTH_SHORT).show();
    }

    private void showDiseaseInfo(int[] labels)
    {
        StringBuilder sb = new StringBuilder();

        if (labels.length == 0)
        {
            sb.append(getString(R.string.msg_no_target));
        }
        else
        {
            boolean[] shown = new boolean[CLASS_NAMES.length];

            for (int i = 0; i < labels.length; i++)
            {
                int id = labels[i];
                if (id < 0 || id >= CLASS_NAMES.length || shown[id])
                    continue;

                shown[id] = true;

                if (sb.length() > 0)
                    sb.append("\n\n");

                String name = CLASS_NAMES[id];
                String info = diseaseMap.get(name);
                if (info == null)
                    info = name + "\n暂无该病害的防治资料";

                sb.append(info);
            }
        }

        textDiseaseInfo.setText(sb.toString());
    }

    private void resetDiseaseInfo()
    {
        textDiseaseInfo.setText(R.string.hint_disease_default);
    }

    private void initDiseaseMap()
    {
        diseaseMap.put("RedRot",
            "RedRot\n" +
            "Control Measures:\n" +
            "（1）Burn diseased sugarcane leaves left in the field after harvest.\n" +
            "（2）Select and cultivate resistant varieties. Source seed canes from disease-free or lightly infected fields, or use tissue-cultured seedlings.\n" +
            "（3）Remove diseased leaves promptly at the early stage of infection to reduce disease severity.\n" +
            "（4）Control borers and other pests in a timely manner. Implement rational water and fertilizer management. Dig drainage ditches in susceptible fields during rainy seasons.\n" +
            "（5）Harvest in good time. For fields prone to red rot, cut sugarcane promptly once mature.");

        diseaseMap.put("RingSpot",
                "Ring Spot\n" +
                "Control Measures:\n" +
                "(1) Sanitize the sugarcane field. Where feasible, burn residual diseased leaves after harvest to reduce primary inoculum sources.\n" +
                "(2) Select and cultivate resistant varieties and strengthen field management to improve cane resistance.\n" +
                "(3) Remove secondary inoculum sources in time. Strip and burn diseased leaves at early infection stage.\n" +
                "(4) Chemical control. For fields with a history of this disease, spray 1% Bordeaux mixture or 70% mancozeb wettable powder at early symptom appearance.");

        diseaseMap.put("BacterialBlight",
                "Bacterial Blight\n" +
                "Control Measures:\n" +
                "(1) Prioritize resistant varieties and obtain healthy, virus-free seed canes from tissue-culture nurseries. Do not retain seed canes from infected fields; this is the core control strategy.\n" +
                "(2) Field sanitation and isolation: Remove infected plants from the field for proper disposal. Disinfect cutting and tillage tools after working in diseased fields to avoid cross-contamination. Avoid continuous cropping in heavily infected plots and implement rational crop rotation.\n" +
                "(3) Field environmental regulation: Improve irrigation and drainage systems to drain stagnant water and reduce field humidity. Avoid excessive nitrogen application; apply balanced fertilizers to boost cane resistance. Adopt proper planting density to improve ventilation and light penetration between rows and reduce humid microenvironments.\n" +
                "(4) Seed cane pretreatment: Disinfect seed canes before planting to lower the risk of primary infection carried by seedlings.\n" +
                "(5) Chemical control: This is a bacterial disease. Foliar protection may be applied at early onset with bactericides registered for bacterial crop diseases. Chemicals serve only as an auxiliary measure and cannot replace seedling management and field sanitation. Always follow local plant protection guidance and pesticide label instructions.");

        diseaseMap.put("Rust",
                "Rust\n" +
                "Control Measures:\n" +
                "(1) Burn diseased sugarcane leaves remaining in the field after harvest.\n" +
                "(2) Select and cultivate resistant varieties.\n" +
                "(3) Reduce field humidity and carry out rational water and fertilizer management.\n" +
                "(4) Chemical control. In severely affected areas, ziram or wettable sulfur may be applied at early disease onset when necessary.");

        diseaseMap.put("Health",
                "Healthy\n" +
                "No disease detected. No treatment required.");

        diseaseMap.put("Mosaic",
                "Mosaic\n" +
                "Control Measures:\n" +
                "(1) Virus elimination treatment for seed canes. Hot water treatment: soak for 20 minutes each day, at 52°C on the first day and 57°C on the second and third days. Seed canes can also be treated with 2000 mg/kg thiouracil or 2,4-dinitrophenol.\n" +
                "(2) Grow highly resistant or immune varieties. Breeding resistant cultivars is the main approach for mosaic control. Varieties such as P.O.J.2878 and Mintang 70/611 show high resistance; Chinese sugarcane and wild thin-stem species have strong resistance. Tolerant high-yield varieties are also optional.\n" +
                "(3) Select disease-free seed canes. Adopt healthy seed cane technology combining heat treatment and shoot-tip meristem culture to produce virus-free seedlings.\n" +
                "(4) Eliminate virus sources. Weed regularly and remove gramineous weeds inside and around fields. Shorten the ratoon cycle; stop ratoon cropping in heavily infected fields. Avoid intercropping with virus hosts such as maize and sorghum. Do not mix sugarcane varieties of different maturity groups. Rogue diseased plants promptly when seedling incidence is below 3% to prevent spread.\n" +
                "(5) Control aphid vectors in a timely manner.");

        diseaseMap.put("Yellow",
                "Yellow Leaf Disease\n" +
                "Control Measures:\n" +
                "(1) Strict quarantine for introduced materials to prevent importation of virus-carrying seed canes.\n" +
                "(2) Plant resistant varieties and healthy seed canes free of yellow leaf virus.\n" +
                "(3) Control aphid vectors in time during sugarcane growth.");
    }

    @Override
    protected void onDestroy()
    {
        super.onDestroy();

        // 页面销毁时释放 native 模型实例与位图，保证退出后不残留内存
        modelncnn.releaseImageModel();

        if (currentBitmap != null)
        {
            currentBitmap.recycle();
            currentBitmap = null;
        }
    }
}
